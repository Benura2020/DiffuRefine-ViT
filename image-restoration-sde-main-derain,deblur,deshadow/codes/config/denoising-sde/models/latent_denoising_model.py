import logging
from collections import OrderedDict

import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel, DistributedDataParallel
from ema_pytorch import EMA

import models.lr_scheduler as lr_scheduler
import models.networks as networks
from models.optimizer import Lion
from models.modules.loss import MatchingLoss

from .base_model import BaseModel

logger = logging.getLogger("base")


class DenoisingModel(BaseModel):
    def __init__(self, opt):
        super(DenoisingModel, self).__init__(opt)

        if opt["dist"]:
            self.rank = torch.distributed.get_rank()
        else:
            self.rank = -1  # non dist training
        train_opt = opt.get("train") or {}

        # define network and load pretrained models
        self.model = networks.define_G(opt).to(self.device)
        self.latent_model = networks.define_L(opt).to(self.device)
        self.encode = self.latent_model.encode
        self.decode = self.latent_model.decode

        # Freeze codec by default (quality-first latent denoising setup).
        self.freeze_latent = train_opt.get("freeze_latent", True)
        if self.freeze_latent:
            for param in self.latent_model.parameters():
                param.requires_grad = False
            self.latent_model.eval()

        if opt["dist"]:
            self.model = DistributedDataParallel(
                self.model, device_ids=[torch.cuda.current_device()]
            )
        else:
            # DataParallel is CUDA-only in practice; keep a single-device model
            # for MPS/CPU training.
            if (
                torch.cuda.is_available()
                and isinstance(opt.get("gpu_ids"), list)
                and len(opt["gpu_ids"]) > 1
            ):
                self.model = DataParallel(self.model)

        self.load()

        if self.is_train:
            self.model.train()
            if not self.freeze_latent:
                self.latent_model.train()

            is_weighted = train_opt["is_weighted"]
            loss_type = train_opt["loss_type"]
            self.loss_fn = MatchingLoss(loss_type, is_weighted).to(self.device)
            self.weight = train_opt["weight"]

            # optimizers
            wd_G = train_opt["weight_decay_G"] if train_opt["weight_decay_G"] else 0
            optim_params = []

            for k, v in self.model.named_parameters():
                if v.requires_grad:
                    optim_params.append(v)
                elif self.rank <= 0:
                    logger.warning("Params [{:s}] will not optimize.".format(k))

            if not self.freeze_latent:
                for k, v in self.latent_model.named_parameters():
                    if v.requires_grad:
                        optim_params.append(v)
                    elif self.rank <= 0:
                        logger.warning("Params [{:s}] will not optimize.".format(k))

            if train_opt["optimizer"] == "Adam":
                self.optimizer = torch.optim.Adam(
                    optim_params,
                    lr=train_opt["lr_G"],
                    weight_decay=wd_G,
                    betas=(train_opt["beta1"], train_opt["beta2"]),
                )
            elif train_opt["optimizer"] == "AdamW":
                self.optimizer = torch.optim.AdamW(
                    optim_params,
                    lr=train_opt["lr_G"],
                    weight_decay=wd_G,
                    betas=(train_opt["beta1"], train_opt["beta2"]),
                )
            elif train_opt["optimizer"] == "Lion":
                self.optimizer = Lion(
                    optim_params,
                    lr=train_opt["lr_G"],
                    weight_decay=wd_G,
                    betas=(train_opt["beta1"], train_opt["beta2"]),
                )
            else:
                logger.warning("Unknown optimizer. Falling back to Adam.")
                self.optimizer = torch.optim.Adam(
                    optim_params,
                    lr=train_opt["lr_G"],
                    weight_decay=wd_G,
                    betas=(train_opt["beta1"], train_opt["beta2"]),
                )

            self.optimizers.append(self.optimizer)

            # schedulers
            if train_opt["lr_scheme"] == "MultiStepLR":
                for optimizer in self.optimizers:
                    self.schedulers.append(
                        lr_scheduler.MultiStepLR_Restart(
                            optimizer,
                            train_opt["lr_steps"],
                            restarts=train_opt["restarts"],
                            weights=train_opt["restart_weights"],
                            gamma=train_opt["lr_gamma"],
                            clear_state=train_opt["clear_state"],
                        )
                    )
            elif train_opt["lr_scheme"] == "TrueCosineAnnealingLR":
                for optimizer in self.optimizers:
                    self.schedulers.append(
                        torch.optim.lr_scheduler.CosineAnnealingLR(
                            optimizer,
                            T_max=train_opt["niter"],
                            eta_min=train_opt["eta_min"],
                        )
                    )
            else:
                raise NotImplementedError("Unsupported lr scheme.")

            self.ema = EMA(self.model, beta=0.995, update_every=10).to(self.device)
            self.log_dict = OrderedDict()

    def feed_data(self, state, LQ, GT=None, state_0=None, LQ_img=None):
        # state/LQ are in latent space for this model.
        self.state = state.to(self.device)
        self.condition = LQ.to(self.device)

        self.state_0 = None
        if state_0 is not None:
            self.state_0 = state_0.to(self.device)
        elif GT is not None:
            # Fallback for compatibility; callers should pass latent state_0.
            self.state_0 = GT.to(self.device)

        # Keep pixel-space GT for reporting visuals/metrics.
        self.gt = GT.to(self.device) if GT is not None else None
        self.lq_img = LQ_img.to(self.device) if LQ_img is not None else None

    def optimize_parameters(self, step, timesteps, sde=None):
        sde.set_mu(self.condition)

        self.optimizer.zero_grad()

        timesteps = timesteps.to(self.device)
        batch_timesteps = timesteps.view(-1)

        noise = sde.noise_fn(self.state, batch_timesteps)
        score = sde.get_score_from_noise(noise, timesteps)

        xt_1_expection = sde.reverse_sde_step_mean(self.state, score, timesteps)
        xt_1_optimum = sde.reverse_optimum_step(self.state, self.state_0, timesteps)
        loss = self.weight * self.loss_fn(xt_1_expection, xt_1_optimum)

        loss.backward()
        self.optimizer.step()
        self.ema.update()

        self.log_dict["loss"] = loss.item()

    def test(self, sde=None, hidden=None, mode="posterior", save_states=False):
        sde.set_mu(self.condition)

        self.model.eval()
        with torch.no_grad():
            if mode == "sde":
                latent = sde.reverse_sde(self.state, save_states=save_states)
            elif mode == "posterior":
                latent = sde.reverse_posterior(self.state, save_states=save_states)
            else:
                raise ValueError("Unsupported sampling mode: {}".format(mode))

            self.output = self.decode(latent, hidden)

        self.model.train()

    def get_current_log(self):
        return self.log_dict

    def get_current_visuals(self, need_GT=True):
        out_dict = OrderedDict()
        if self.lq_img is not None:
            out_dict["Input"] = self.lq_img.detach()[0].float().cpu()
        else:
            out_dict["Input"] = self.condition.detach()[0].float().cpu()
        out_dict["Output"] = self.output.detach()[0].float().cpu()
        if need_GT and self.gt is not None:
            out_dict["GT"] = self.gt.detach()[0].float().cpu()
        return out_dict

    def print_network(self):
        s, n = self.get_network_description(self.model)
        if isinstance(self.model, nn.DataParallel) or isinstance(
            self.model, DistributedDataParallel
        ):
            net_struc_str = "{} - {}".format(
                self.model.__class__.__name__, self.model.module.__class__.__name__
            )
        else:
            net_struc_str = "{}".format(self.model.__class__.__name__)
        if self.rank <= 0:
            logger.info(
                "Network G structure: {}, with parameters: {:,d}".format(
                    net_struc_str, n
                )
            )
            logger.info(s)

    def load(self):
        load_path_G = self.opt["path"]["pretrain_model_G"]
        if load_path_G is not None:
            logger.info("Loading model for G [{:s}] ...".format(load_path_G))
            self.load_network(load_path_G, self.model, self.opt["path"]["strict_load"])

        load_path_L = self.opt["path"].get("pretrain_model_L", None)
        if load_path_L is not None:
            logger.info("Loading model for L [{:s}] ...".format(load_path_L))
            self.load_network(
                load_path_L, self.latent_model, self.opt["path"]["strict_load"]
            )

    def save(self, iter_label):
        self.save_network(self.model, "G", iter_label)
        self.save_network(self.ema.ema_model, "EMA", "lastest")
        if not self.freeze_latent:
            self.save_network(self.latent_model, "L", iter_label)
