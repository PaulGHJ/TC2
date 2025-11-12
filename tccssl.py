import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from copy import deepcopy
from learner import Learner 

class FactorExtractor(nn.Module):
    def __init__(self, input_dim, factor_dim, n_factors):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, factor_dim * n_factors)
        )
        self.factor_dim = factor_dim
        self.n_factors = n_factors

    def forward(self, S):
        V = self.mlp(S.flatten())
        V = V.view(self.factor_dim, self.n_factors)
        return F.normalize(V, dim=0)


class WeightExtractor(nn.Module):
    def __init__(self, input_dim, n_factors):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_factors)
        )

    def forward(self, z):
        return self.mlp(z)


class TCSSL(nn.Module):
    def __init__(self, args, config):

        super().__init__()

        self.update_lr = args.update_lr
        self.meta_lr = args.meta_lr
        self.update_step = args.update_step
        self.update_step_test = args.update_step_test
        self.lambda_s = args.lambda_s
        self.n_factors = args.n_factors

        self.net = Learner(config, args.imgc, args.imgsz)
        print("after Learner")
        
        # self.repr_dim = config[-1][1]
        self.repr_dim = config[-1][1][1]

        self.f_v = FactorExtractor((self.repr_dim + 1) * self.repr_dim, self.repr_dim, self.n_factors)
        self.f_w = WeightExtractor(self.repr_dim, self.n_factors)
        print("after FactorExtractor")


        self.f_optim = torch.optim.Adam(
            list(self.f_v.parameters()) + list(self.f_w.parameters()),
            lr=self.meta_lr
        )
        self.meta_optim = torch.optim.Adam(self.net.parameters(), lr=self.meta_lr)

        print("TCSSL init end")


    def get_statistics(self, features):
        mean = features.mean(dim=0)
        cov = torch.cov(features.T)
        return torch.cat([mean.unsqueeze(0), cov], dim=0)

    def compute_tc2_loss(self, z):
        S = self.get_statistics(z)
        V = self.f_v(S)
        W = self.f_w(z)
        z_recon = torch.matmul(W, V.T)
        loss_recon = F.mse_loss(z_recon, z)
        loss_sparse = W.abs().mean()
        return loss_recon + self.lambda_s * loss_sparse

    def forward(self, x_spt, y_spt, x_qry, y_qry):
        task_num, setsz, c, h, w = x_spt.size()
        querysz = x_qry.size(1)
        corrects = [0 for _ in range(self.update_step + 1)]


        for i in range(task_num):
            # z_spt = self.net.feature(x_spt[i])
            _, z_spt = self.net(x_spt[i], return_features=True)

            tc2_loss = self.compute_tc2_loss(z_spt)
            self.f_optim.zero_grad()
            tc2_loss.backward()
            self.f_optim.step()

            logits = self.net(x_spt[i])
            loss = F.cross_entropy(logits, y_spt[i])
            grads = torch.autograd.grad(loss, self.net.parameters(), create_graph=True)
            fast_weights = [p - self.update_lr * g for p, g in zip(self.net.parameters(), grads)]

            with torch.no_grad():
                pred_q = self.net(x_qry[i]).argmax(dim=1)
                corrects[0] += torch.eq(pred_q, y_qry[i]).sum().item()

            for k in range(1, self.update_step + 1):
                logits = self.net(x_spt[i], fast_weights)
                loss = F.cross_entropy(logits, y_spt[i])
                grads = torch.autograd.grad(loss, fast_weights, create_graph=True)
                fast_weights = [p - self.update_lr * g for p, g in zip(fast_weights, grads)]

                with torch.no_grad():
                    pred_q = self.net(x_qry[i], fast_weights).argmax(dim=1)
                    corrects[k] += torch.eq(pred_q, y_qry[i]).sum().item()

        self.meta_optim.zero_grad()
        total_loss = torch.tensor(0.0, requires_grad=True).to(x_spt.device)
        for i in range(task_num):
            logits = self.net(x_qry[i])
            total_loss = total_loss + F.cross_entropy(logits, y_qry[i])
        (total_loss / task_num).backward()
        self.meta_optim.step()

        accs = np.array(corrects) / (querysz * task_num)
        return accs

    def finetunning(self, x_spt, y_spt, x_qry, y_qry):
        querysz = x_qry.size(0)
        corrects = [0 for _ in range(self.update_step_test + 1)]
        net = deepcopy(self.net)

        logits = net(x_spt)
        loss = F.cross_entropy(logits, y_spt)
        grads = torch.autograd.grad(loss, net.parameters())
        fast_weights = [p - self.update_lr * g for p, g in zip(net.parameters(), grads)]

        with torch.no_grad():
            pred_q = net(x_qry).argmax(dim=1)
            corrects[0] = torch.eq(pred_q, y_qry).sum().item()

        with torch.no_grad():
            pred_q = net(x_qry, fast_weights).argmax(dim=1)
            corrects[1] = torch.eq(pred_q, y_qry).sum().item()

        for k in range(1, self.update_step_test):
            logits = net(x_spt, fast_weights)
            loss = F.cross_entropy(logits, y_spt)
            grads = torch.autograd.grad(loss, fast_weights)
            fast_weights = [p - self.update_lr * g for p, g in zip(fast_weights, grads)]

            with torch.no_grad():
                pred_q = net(x_qry, fast_weights).argmax(dim=1)
                corrects[k + 1] = torch.eq(pred_q, y_qry).sum().item()

        del net
        accs = np.array(corrects) / querysz
        return accs