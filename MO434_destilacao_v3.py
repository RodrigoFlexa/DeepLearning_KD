# -*- coding: utf-8 -*-
# %% [markdown]
# # Destilação de conhecimento — MO434 (versão estendida)
#
# **Esquema do projeto.** Professor pré-treinado na ImageNet com **encoder congelado**;
# Fase 1 treina só o classificador linear do professor; Fase 2 treina um aluno
# (*encoder + predictor*) para reproduzir a representação do professor; Fase 3 avalia
# acurácia e custo (parâmetros, GFLOPs).
#
# **Datasets:** CIFAR-10 (fácil), STL-10 (classes tipo ImageNet, 96×96, **apenas 5 000
# rótulos** + 100k sem rótulo — cenário em que destilar o prior do professor deveria valer
# mais do que treinar do zero) e **FGVC-Aircraft** (100 classes fine-grained — dataset
# **difícil**, onde as features da ImageNet ajudam menos e a Q1 fica mais discriminante).
#
# **Mapa experimentos ↔ perguntas do comando:**
#
# | Bloco | Pergunta | O que varia | O que fica fixo |
# |---|---|---|---|
# | E1 | Q1 — qual professor transfere melhor? | professor ∈ {ResNet-50, VGG-16-BN, ConvNeXt-Tiny} | aluno de referência, alvo `pooled`, α=β=1 |
# | E2 | Q2 — o que o aluno deve prever? | alvo ∈ {`pooled`, `featmap`} | melhor professor, aluno de referência |
# | E3 | Q3 — melhores arquiteturas do aluno? | 7 encoders (3 famílias artesanais + 2 da literatura) e 2 predictors | melhor professor, alvo `pooled` |
# | E4 | Q4 — função de perda? | (α, β) ∈ {(1,0), (0,1), (1,1), (10,1)} + baseline *from scratch* | professor, aluno, alvo |
# | E5 | Q5 — o que usar da literatura? | + termos relacionais RKD-D/RKD-A (Park et al., 2019) | professor, aluno, alvo |
# | E6 | extensão (Q4/Q5) | + 100k imagens **sem rótulo** do STL-10 no termo MSE (destilação semi-supervisionada) | professor, alvo |
# | E7 | confirmações (Q1/Q4) | melhores receitas no professor VGG; α=10 e RKD no STL-10; semente extra | — |
#
# Cada bloco tem uma flag `RUN_E*` e os resultados são acumulados em um CSV: execuções
# repetidas com a mesma configuração são **puladas automaticamente** (dá para rodar por
# partes, desligar o computador e retomar).

# %% [markdown]
# ## 0. Ambiente
#
# Máquina alvo: GPU local (RTX 4070 notebook, 8 GB VRAM, 32 GB RAM). Três decisões de
# engenharia para caber nesse orçamento:
#
# 1. **AMP (precisão mista)** em todos os passes de GPU;
# 2. **cache das representações pooled do professor** (imagem normal e espelhada) — o
#    professor sai do laço de treino do aluno quando o alvo é `pooled`;
# 3. o backbone do professor fica **na CPU** fora dos momentos em que é necessário
#    (só volta à GPU para alvo `featmap`).

# %%
# Primeira execução (descomente se necessário):
# !pip install torch torchvision thop matplotlib pandas

import os, copy, time, random
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms, datasets, models

try:
    from IPython.display import display
except Exception:  # execução como script
    display = print

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

set_seed(42)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = (DEVICE == "cuda")
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")
print("Dispositivo:", DEVICE, "| AMP:", USE_AMP)
print("Torch:", torch.__version__, "| Torchvision:", torchvision.__version__)

# %% [markdown]
# ## 1. Configuração central
#
# Hiperparâmetros globais em um lugar só. `EPOCHS_BY_DATASET` é maior no STL-10 porque
# cada época vê só 5 000 imagens (uma época do STL custa ~1/10 de uma do CIFAR).

# %%
IMG_SIZE      = 224     # entrada esperada pelos professores ImageNet
BATCH_SIZE    = 64      # reduza para 32 se faltar VRAM
NUM_WORKERS   = 0 if os.name == "nt" else 4
# ^ no Windows nativo, classes de Dataset definidas no notebook não "picklam" para os
#   workers; use 0 (ou rode em WSL2/Colab com 4). Linux/WSL: 4 acelera bastante.
TEACHER_EPOCHS    = 12      # fase 1 (linear sobre cache) — custa segundos
TEACHER_DROPOUT   = 0.1
STUDENT_DROPOUT   = 0.2
EPOCHS_BY_DATASET = {"cifar10": 15, "stl10": 40, "aircraft": 60}  # aircraft é difícil (100 classes)
LR_TEACHER, LR_STUDENT, WD = 1e-3, 1e-3, 1e-4

TEACHERS      = ["resnet50", "vgg16", "convnext_tiny"]
DATASETS_USED = ["cifar10", "stl10", "aircraft"]

CACHE_DIR   = "./cache"            # caches de features + classificadores da fase 1
BEST_DIR    = "./best_students"    # melhor aluno salvo por (professor, dataset)
RESULTS_CSV = "./resultados_v2.csv"
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(BEST_DIR, exist_ok=True)

# %% [markdown]
# ## 2. Dados
#
# Três datasets, todos redimensionados para 224×224 (quadrado) com normalização ImageNet —
# o aluno recebe **exatamente a mesma entrada** do professor, para que as representações
# sejam comparáveis. A única ampliação de dados é o espelhamento horizontal, para isolar o
# efeito do esquema de destilação.
#
# - **CIFAR-10** (10 classes, 32×32 → 224): referência fácil, muitos dados.
# - **STL-10** (10 classes, 96×96): classes tipo ImageNet, só 5 000 rótulos + 100k sem
#   rótulo (usadas no E6).
# - **FGVC-Aircraft** (100 classes, *variant*): dataset **difícil** e fine-grained —
#   variantes de aeronaves muito parecidas (ex.: 737-700 vs 737-800), ~6,7k imagens de
#   treino. As features genéricas da ImageNet ajudam menos aqui, então a Q1 (qual professor
#   transfere melhor) fica bem mais discriminante. Removemos a faixa de copyright de 20px do
#   rodapé antes do resize.
#
# Para cada dataset guardamos três vistas: `train_aug` (transformação com flip aleatório,
# usada no caminho sem cache), `train_eval` (determinística, usada para construir o cache
# de alvos — o flip é aplicado depois, de forma pareada com o alvo) e `test`.
#
# *Atenção:* o download do STL-10 (~2,6 GB) e do FGVC-Aircraft (~2,8 GB) ocorre uma vez só.

# %%
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

class CropBottom:
    """Remove os últimos `px` pixels da imagem (faixa de copyright do FGVC-Aircraft).
    Classe de nível de módulo (picklável) para funcionar com num_workers>0."""
    def __init__(self, px=0):
        self.px = px
    def __call__(self, im):
        if self.px <= 0:
            return im
        w, h = im.size
        return im.crop((0, 0, w, h - self.px))

def build_transforms(img_size=IMG_SIZE, crop_bottom=0):
    # Resize para quadrado (img_size, img_size): para CIFAR/STL (já quadrados) é idêntico ao
    # Resize(int); para imagens não-quadradas (ex.: FGVC-Aircraft) garante lotes colacionáveis.
    pre = [CropBottom(crop_bottom)] if crop_bottom > 0 else []
    train_tf = transforms.Compose(pre + [
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose(pre + [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf

_DATA_BANK = {}

def get_data(name):
    """Constrói (uma vez) e devolve as vistas do dataset pedido."""
    if name in _DATA_BANK:
        return _DATA_BANK[name]
    train_tf, eval_tf = build_transforms()
    if name == "cifar10":
        train_aug  = datasets.CIFAR10("./data", train=True,  download=True, transform=train_tf)
        train_eval = datasets.CIFAR10("./data", train=True,  download=True, transform=eval_tf)
        test       = datasets.CIFAR10("./data", train=False, download=True, transform=eval_tf)
        n_classes  = 10
    elif name == "stl10":
        train_aug  = datasets.STL10("./data", split="train", download=True, transform=train_tf)
        train_eval = datasets.STL10("./data", split="train", download=True, transform=eval_tf)
        test       = datasets.STL10("./data", split="test",  download=True, transform=eval_tf)
        n_classes  = 10
    elif name == "aircraft":
        # FGVC-Aircraft (fine-grained, dataset "difícil"): 100 variantes muito parecidas
        # (ex.: 737-700 vs 737-800), ~6,7k imagens de treino. annotation_level="variant" => 100
        # classes; usamos trainval (train+val) p/ treino. Transforms próprias: remove a faixa de
        # copyright de 20px do rodapé + resize quadrado.
        a_train_tf, a_eval_tf = build_transforms(crop_bottom=20)
        train_aug  = datasets.FGVCAircraft("./data", split="trainval", annotation_level="variant",
                                           download=True, transform=a_train_tf)
        train_eval = datasets.FGVCAircraft("./data", split="trainval", annotation_level="variant",
                                           download=True, transform=a_eval_tf)
        test       = datasets.FGVCAircraft("./data", split="test", annotation_level="variant",
                                           download=True, transform=a_eval_tf)
        n_classes  = 100
    else:
        raise ValueError(name)
    entry = dict(train_aug=train_aug, train_eval=train_eval, test=test, n_classes=n_classes,
                 test_loader=DataLoader(test, batch_size=BATCH_SIZE, shuffle=False,
                                        num_workers=NUM_WORKERS, pin_memory=True))
    _DATA_BANK[name] = entry
    print(f"[dados] {name}: {len(train_eval)} treino / {len(test)} teste / {n_classes} classes")
    return entry

# %% [markdown]
# ## 3. Professores (Q1)
#
# Os três professores citados no enunciado, todos pré-treinados na ImageNet e adaptados à
# mesma macroestrutura *encoder → GAP → classificador linear*:
#
# | Professor | C (dim. latente) | Observação |
# |---|---|---|
# | ResNet-50 | 2048 | referência clássica residual |
# | VGG-16-BN | 512  | rede "plana"; usamos a variante com BatchNorm (mais estável) e GAP no lugar das FC originais |
# | ConvNeXt-Tiny | 768 | CNN moderna (2022); omitimos a LayerNorm da cabeça original — o classificador é re-treinado mesmo |
#
# Em todos: entrada 224×224 → mapa pré-GAP **C×7×7** → vetor pós-GAP **C-d**.
# O backbone é **sempre congelado** (BatchNorm em modo de inferência inclusive).

# %%
def build_teacher_backbone(name, pretrained=True):
    """Devolve (backbone até o mapa pré-GAP, dimensão C). Módulo na CPU."""
    if name == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = models.resnet50(weights=w)
        backbone = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                                 net.layer1, net.layer2, net.layer3, net.layer4)
        feat_dim = net.fc.in_features                      # 2048
    elif name == "vgg16":
        w = models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.vgg16_bn(weights=w)
        backbone = net.features                            # (B, 512, 7, 7)
        feat_dim = 512
    elif name == "convnext_tiny":
        w = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.convnext_tiny(weights=w)
        backbone = net.features                            # (B, 768, 7, 7)
        feat_dim = 768
    else:
        raise ValueError(name)
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()
    return backbone, feat_dim

def make_classifier(feat_dim, n_classes, dropout_p=TEACHER_DROPOUT):
    return nn.Sequential(nn.Dropout(dropout_p), nn.Linear(feat_dim, n_classes))

def count_params(*modules):
    return sum(p.numel() for m in modules for p in m.parameters())

# %% [markdown]
# ### Fase 1 com cache de representações
#
# Para cada par (professor, dataset) fazemos **três passes congelados** pelo backbone:
# treino normal, treino espelhado e teste. Os vetores pooled (fp16) ficam na RAM e em
# disco (`./cache`). Com eles:
#
# - a Fase 1 vira um treino linear sobre tensores em memória (segundos);
# - na Fase 2 com alvo `pooled`, o professor **sai do laço de treino**: o alvo de cada
#   imagem (normal ou espelhada) é apenas indexado do cache. É isso que torna a grade de
#   ~30 execuções viável em uma GPU de notebook.

# %%
_TEACHER_BANK = {}

@torch.no_grad()
def _pooled_pass(backbone, loader, flip=False):
    feats, ys = [], []
    backbone.eval()
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        if flip:
            x = torch.flip(x, dims=[-1])
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            z = F.adaptive_avg_pool2d(backbone(x), 1).flatten(1)
        feats.append(z.half().cpu()); ys.append(y)
    return torch.cat(feats), torch.cat(ys)

def _train_linear_on_cache(clf, Z, Y, epochs=TEACHER_EPOCHS, lr=LR_TEACHER, bs=512):
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=WD)
    ce = nn.CrossEntropyLoss()
    for ep in range(epochs):
        clf.train()
        perm = torch.randperm(Z.size(0))
        for i in range(0, Z.size(0), bs):
            idx = perm[i:i + bs]
            z = Z[idx].float().to(DEVICE)
            y = Y[idx].to(DEVICE)
            loss = ce(clf(z), y)
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()

def get_teacher(tname, dset):
    """Professor pronto para (tname, dset): fase 1 treinada, caches em RAM, tudo congelado."""
    key = (tname, dset)
    if key in _TEACHER_BANK:
        return _TEACHER_BANK[key]
    data = get_data(dset)
    cache_path = os.path.join(CACHE_DIR, f"{tname}_{dset}.pt")

    backbone, feat_dim = build_teacher_backbone(tname, pretrained=True)
    clf = make_classifier(feat_dim, data["n_classes"]).to(DEVICE)

    if os.path.exists(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        train_n, train_f = blob["train_n"], blob["train_f"]
        train_y, test_n, test_y = blob["train_y"], blob["test_n"], blob["test_y"]
        clf.load_state_dict(blob["clf"]); t_acc = blob["acc"]
        print(f"[professor {tname}/{dset}] cache carregado | linear-probe acc={t_acc:.4f}")
    else:
        backbone = backbone.to(DEVICE)
        t0 = time.time()
        tr_loader = DataLoader(data["train_eval"], batch_size=BATCH_SIZE, shuffle=False,
                               num_workers=NUM_WORKERS, pin_memory=True)
        train_n, train_y = _pooled_pass(backbone, tr_loader)
        train_f, _       = _pooled_pass(backbone, tr_loader, flip=True)
        test_n,  test_y  = _pooled_pass(backbone, data["test_loader"])
        print(f"[professor {tname}/{dset}] caches em {(time.time()-t0)/60:.1f} min "
              f"({tuple(train_n.shape)})")
        # Fase 1: treino linear (com flip como aumento) + avaliação
        Z = torch.cat([train_n, train_f]); Y = torch.cat([train_y, train_y])
        _train_linear_on_cache(clf, Z, Y)
        with torch.no_grad():
            logits = clf(test_n.float().to(DEVICE))
            t_acc = (logits.argmax(1).cpu() == test_y).float().mean().item()
        print(f"[professor {tname}/{dset}] linear-probe acc={t_acc:.4f}")
        torch.save(dict(train_n=train_n, train_f=train_f, train_y=train_y,
                        test_n=test_n, test_y=test_y,
                        clf=clf.state_dict(), acc=t_acc), cache_path)

    for p in clf.parameters():
        p.requires_grad = False
    clf.eval()
    backbone = backbone.cpu()          # só volta à GPU quando o alvo for `featmap`
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    entry = dict(name=tname, dataset=dset, backbone=backbone, clf=clf, feat_dim=feat_dim,
                 acc=t_acc, train_n=train_n, train_f=train_f,
                 test_n=test_n, test_y=test_y)
    _TEACHER_BANK[key] = entry
    return entry

# %% [markdown]
# ### Custo dos professores (referência para a Q3)
#
# Parâmetros e GFLOPs do backbone de cada professor (independem do dataset). A tabela é a
# régua contra a qual os alunos devem "economizar consideravelmente".

# %%
def measure_gflops(modules, img_size=IMG_SIZE):
    """GFLOPs (~2×MACs) de uma composição de módulos aplicados em sequência, na CPU."""
    try:
        from thop import profile
    except ImportError:
        print("thop indisponível — rode: pip install thop")
        return float("nan")
    class _W(nn.Module):
        def __init__(self, mods):
            super().__init__(); self.mods = nn.ModuleList(mods)
        def forward(self, x):
            for m in self.mods:
                x = m(x)
            return x
    w = copy.deepcopy(_W(list(modules))).cpu().eval()
    macs, _ = profile(w, inputs=(torch.randn(1, 3, img_size, img_size),), verbose=False)
    return 2 * macs / 1e9

RUN_TEACHER_COST = True
TEACHER_COST = {}
if RUN_TEACHER_COST:
    rows = []
    for tname in TEACHERS:
        bb, fd = build_teacher_backbone(tname, pretrained=False)  # mesma arquitetura, sem download
        p = count_params(bb) / 1e6
        g = measure_gflops([bb])
        TEACHER_COST[tname] = dict(params_M=p, gflops=g)
        rows.append(dict(professor=tname, C=fd, params_M=round(p, 2), gflops=round(g, 2)))
        del bb
    display(pd.DataFrame(rows))

# %% [markdown]
# ## 4. Alunos (Q3) — arquiteturas construídas por nós + baselines da literatura
#
# A pedido do professor, os alunos principais são **redes nossas**, cada uma com uma
# justificativa de projeto. Todas recebem 224×224 e produzem um mapa **C_aluno×7×7**
# (mesma grade espacial do professor):
#
# | Família | Ideia central | Justificativa |
# |---|---|---|
# | **DWSep** (S/M/L/XL) | convoluções separáveis em profundidade (estilo MobileNetV1) | fatorar conv. 3×3 em depthwise+pointwise corta parâmetros/FLOPs em ~8–9× com pouca perda de capacidade — direto ao objetivo de economia da Q3 |
# | **MiniResNet** (S/M/L/XL) | blocos residuais básicos, implementados do zero | atalhos residuais facilitam a otimização de redes mais profundas; hipótese: ajudam o aluno a imitar a *geometria* da representação de um professor residual |
# | **PlainNet** (S/M/L) | pilha "plana" conv3×3+BN+ReLU com maxpool (estilo VGG-mini) | grupo de controle: mesmo orçamento aproximado, sem atalhos nem fatoração — mede quanto as duas ideias acima realmente valem |
#
# **Escada de capacidade (estudo de escala).** Cada família artesanal vem em vários
# tamanhos (S → XL), variando *largura* (`width`) e *profundidade* (`blocks`) de forma
# monotônica. Isso responde diretamente à pergunta "aumentar a rede do aluno faz ele
# aprender melhor?": basta ler a acurácia ao longo da escada, com o predictor fixo. Como o
# `params_M` no CSV inclui a cabeça de projeção (→C, que cresce com `out_channels`), a
# análise de escala usa **parâmetros/GFLOPs só do encoder** (seção de consolidação).
#
# *Memória:* as variantes **L/XL** são bem maiores; se faltar VRAM, reduza `BATCH_SIZE`
# para 32 (ou 16) ou encurte a lista `E3_STUDENTS` no bloco E3.
#
# Como **baselines externas** (claramente rotuladas: o aluno "oficial" do projeto é
# artesanal), incluímos duas redes da literatura **inicializadas do zero** (sem pesos
# pré-treinados — senão a comparação seria injusta): **ResNet-18** (limite superior de
# capacidade) e **MobileNetV3-Small** (eficiência de engenharia madura).

# %%
def conv_bn(inp, oup, stride=1):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup), nn.ReLU(inplace=True))

def dw_sep(inp, oup, stride=1):
    """Convolução separável em profundidade: depthwise 3×3 + pointwise 1×1."""
    return nn.Sequential(
        nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
        nn.BatchNorm2d(inp), nn.ReLU(inplace=True),
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup), nn.ReLU(inplace=True))

class DWSepEncoder(nn.Module):
    """Família 1 — separável em profundidade. 224 → 7."""
    def __init__(self, width=1.0, blocks=(1, 2, 2, 1)):
        super().__init__()
        c = [int(32*width), int(64*width), int(128*width), int(256*width), int(512*width)]
        layers = [conv_bn(3, c[0], stride=2)]            # 224 -> 112
        layers += [dw_sep(c[0], c[1], stride=2)]         # 112 -> 56
        for _ in range(blocks[0]): layers += [dw_sep(c[1], c[1])]
        layers += [dw_sep(c[1], c[2], stride=2)]         # 56 -> 28
        for _ in range(blocks[1]): layers += [dw_sep(c[2], c[2])]
        layers += [dw_sep(c[2], c[3], stride=2)]         # 28 -> 14
        for _ in range(blocks[2]): layers += [dw_sep(c[3], c[3])]
        layers += [dw_sep(c[3], c[4], stride=2)]         # 14 -> 7
        for _ in range(blocks[3]): layers += [dw_sep(c[4], c[4])]
        self.features = nn.Sequential(*layers)
        self.out_channels = c[4]
    def forward(self, x):
        return self.features(x)

class BasicBlock(nn.Module):
    """Bloco residual básico (3×3 + 3×3 com atalho), implementação própria."""
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                       nn.BatchNorm2d(cout))
        else:
            self.short = nn.Identity()
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.short(x))

class MiniResNetEncoder(nn.Module):
    """Família 2 — residual enxuta. Stem stride 2 + 4 estágios stride 2 → 224/32 = 7."""
    def __init__(self, width=1.0, blocks=(1, 1, 2, 1)):
        super().__init__()
        c = [max(8, int(48*width)), int(96*width), int(192*width), int(384*width)]
        layers = [conv_bn(3, c[0], stride=2)]            # 224 -> 112
        cin = c[0]
        for ci, nb in zip(c, blocks):
            for b in range(nb):
                layers.append(BasicBlock(cin, ci, stride=2 if b == 0 else 1))
                cin = ci
        self.features = nn.Sequential(*layers)
        self.out_channels = c[-1]
    def forward(self, x):
        return self.features(x)

class PlainEncoder(nn.Module):
    """Família 3 — controle "plano" estilo VGG-mini: conv-conv-pool por estágio."""
    def __init__(self, width=1.0):
        super().__init__()
        c = [int(32*width), int(64*width), int(128*width), int(256*width), int(384*width)]
        layers = [conv_bn(3, c[0], stride=2)]            # 224 -> 112
        cin = c[0]
        for ci in c[1:]:
            layers += [conv_bn(cin, ci), conv_bn(ci, ci), nn.MaxPool2d(2)]
            cin = ci                                     # 112 -> 56 -> 28 -> 14 -> 7
        self.features = nn.Sequential(*layers)
        self.out_channels = c[-1]
    def forward(self, x):
        return self.features(x)

class TorchvisionEncoder(nn.Module):
    """Adapta um modelo do torchvision (do zero) à interface mapa C×7×7."""
    def __init__(self, features, out_channels):
        super().__init__()
        self.features = features
        self.out_channels = out_channels
    def forward(self, x):
        return self.features(x)

def build_lit_encoder(name):
    if name == "resnet18":
        net = models.resnet18(weights=None)              # do zero!
        feats = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                              net.layer1, net.layer2, net.layer3, net.layer4)
        return TorchvisionEncoder(feats, 512)
    if name == "mobilenet_v3_small":
        net = models.mobilenet_v3_small(weights=None)    # do zero!
        return TorchvisionEncoder(net.features, 576)
    raise ValueError(name)

STUDENT_ZOO = {
    # --- Família 1: separável em profundidade — escada de capacidade S → XL ---
    "DWSep-S":        dict(family="artesanal-separável", make=lambda: DWSepEncoder(width=0.5, blocks=(1, 1, 1, 1))),
    "DWSep-M":        dict(family="artesanal-separável", make=lambda: DWSepEncoder(width=1.0, blocks=(1, 2, 2, 1))),
    "DWSep-L":        dict(family="artesanal-separável", make=lambda: DWSepEncoder(width=1.5, blocks=(2, 3, 3, 2))),
    "DWSep-XL":       dict(family="artesanal-separável", make=lambda: DWSepEncoder(width=2.0, blocks=(2, 3, 4, 2))),
    # --- Família 2: residual enxuta — escada de capacidade S → XL ---
    "MiniResNet-S":   dict(family="artesanal-residual",  make=lambda: MiniResNetEncoder(width=0.5, blocks=(1, 1, 1, 1))),
    "MiniResNet-M":   dict(family="artesanal-residual",  make=lambda: MiniResNetEncoder(width=1.0, blocks=(1, 1, 2, 1))),
    "MiniResNet-L":   dict(family="artesanal-residual",  make=lambda: MiniResNetEncoder(width=1.5, blocks=(2, 2, 3, 2))),
    "MiniResNet-XL":  dict(family="artesanal-residual",  make=lambda: MiniResNetEncoder(width=2.0, blocks=(2, 2, 4, 2))),
    # --- Família 3: plana estilo VGG-mini — escada de capacidade S → L ---
    "PlainNet-S":     dict(family="artesanal-plana",     make=lambda: PlainEncoder(width=0.5)),
    "PlainNet-M":     dict(family="artesanal-plana",     make=lambda: PlainEncoder(width=1.0)),
    "PlainNet-L":     dict(family="artesanal-plana",     make=lambda: PlainEncoder(width=1.5)),
    # --- Baselines da literatura (inicializadas do zero) ---
    "ResNet18-lit":   dict(family="literatura",          make=lambda: build_lit_encoder("resnet18")),
    "MobileNetV3S-lit": dict(family="literatura",        make=lambda: build_lit_encoder("mobilenet_v3_small")),
}

# %% [markdown]
# ### Predictor (Q2 e Q3)
#
# O *predictor* leva a saída do encoder ao espaço do professor. Dois alvos (Q2) e duas
# arquiteturas (Q3):
#
# - alvo **`pooled`**: GAP + cabeça densa → vetor C-d;
# - alvo **`featmap`**: convoluções 1×1 → mapa C×7×7 (o GAP + classificador do professor
#   são aplicados depois para obter logits);
# - `arch="mlp"`: duas camadas (mais capacidade) — **atenção**: a projeção para C=2048
#   domina os parâmetros dos alunos pequenos;
# - `arch="linear"`: uma única projeção — testa se vale pagar a cabeça grande.

# %%
class Predictor(nn.Module):
    def __init__(self, in_channels, feat_dim, target="pooled", arch="mlp",
                 dropout_p=STUDENT_DROPOUT, spatial=7):
        super().__init__()
        self.target = target
        if target == "pooled":
            self.gap = nn.AdaptiveAvgPool2d(1)
            if arch == "mlp":
                self.head = nn.Sequential(
                    nn.Dropout(dropout_p),
                    nn.Linear(in_channels, feat_dim), nn.ReLU(inplace=True),
                    nn.Dropout(dropout_p),
                    nn.Linear(feat_dim, feat_dim))
            else:
                self.head = nn.Linear(in_channels, feat_dim)
        else:
            self.adapt = nn.AdaptiveAvgPool2d(spatial)
            if arch == "mlp":
                self.head = nn.Sequential(
                    nn.Conv2d(in_channels, feat_dim, 1, bias=False),
                    nn.BatchNorm2d(feat_dim), nn.ReLU(inplace=True),
                    nn.Dropout2d(dropout_p),
                    nn.Conv2d(feat_dim, feat_dim, 1))
            else:
                self.head = nn.Conv2d(in_channels, feat_dim, 1)
    def forward(self, x):
        if self.target == "pooled":
            return self.head(torch.flatten(self.gap(x), 1))   # (B, C)
        return self.head(self.adapt(x))                       # (B, C, 7, 7)

# %% [markdown]
# ## 5. Perdas (Q4 e Q5)
#
# $$\mathcal{L} = \alpha\,\mathrm{MSE}(r_a, r_p) + \beta\,\mathrm{CE}(\mathrm{clf}(r_a), y)
#   + \gamma_d\,\mathcal{L}_{\mathrm{RKD\text{-}D}} + \gamma_a\,\mathcal{L}_{\mathrm{RKD\text{-}A}}$$
#
# - **MSE** (FitNets): aproxima cada representação individualmente. Repare que
#   MSE≈0,06 e CE≈1–2 no início: com α=β=1 a CE domina — daí a configuração (10, 1) na
#   ablação da Q4.
# - **CE pelo classificador congelado**: impede soluções degeneradas do MSE e dá um
#   baseline interessante sozinha (β=1, α=0 = treinar o aluno "para a cabeça do professor").
# - **RKD** (Park et al., CVPR 2019 — Q5): em vez de casar pontos um a um, casa a
#   **estrutura relacional** do lote — distâncias par a par (RKD-D) e ângulos de tripletas
#   (RKD-A) — entre os espaços do aluno e do professor. Implementação fiel ao artigo
#   (Huber loss; distâncias normalizadas pela média do lote).

# %%
def _pdist(e, eps=1e-12):
    e2 = e.pow(2).sum(dim=1)
    d2 = (e2.unsqueeze(1) + e2.unsqueeze(0) - 2 * (e @ e.t())).clamp(min=eps)
    d = d2.sqrt().clone()
    d[range(len(e)), range(len(e))] = 0
    return d

def rkd_distance_loss(s, t):
    """RKD-D: casa matrizes de distância par a par, normalizadas pela média (>0)."""
    with torch.no_grad():
        td = _pdist(t)
        td = td / td[td > 0].mean().clamp(min=1e-8)
    sd = _pdist(s)
    sd = sd / sd[sd > 0].mean().clamp(min=1e-8)
    return F.smooth_l1_loss(sd, td)

def rkd_angle_loss(s, t):
    """RKD-A: casa os cossenos dos ângulos formados por tripletas do lote."""
    with torch.no_grad():
        tdif = t.unsqueeze(0) - t.unsqueeze(1)
        tang = torch.bmm(F.normalize(tdif, p=2, dim=2),
                         F.normalize(tdif, p=2, dim=2).transpose(1, 2)).view(-1)
    sdif = s.unsqueeze(0) - s.unsqueeze(1)
    sang = torch.bmm(F.normalize(sdif, p=2, dim=2),
                     F.normalize(sdif, p=2, dim=2).transpose(1, 2)).view(-1)
    return F.smooth_l1_loss(sang, tang)

# %% [markdown]
# ## 6. Infraestrutura de treino
#
# `CachedDistillDataset` devolve `(imagem, rótulo, alvo_do_professor)`: a imagem vem da
# vista determinística e, com prob. 0,5, é espelhada — junto com o alvo correspondente do
# cache (calculado sobre a imagem espelhada). Assim mantemos o aumento de dados **sem
# rodar o professor** durante o treino do aluno.

# %%
class CachedDistillDataset(Dataset):
    def __init__(self, base_eval_ds, targets_normal, targets_flip):
        self.ds = base_eval_ds
        self.tn = targets_normal     # fp16, (N, C)
        self.tf = targets_flip
    def __len__(self):
        return len(self.ds)
    def __getitem__(self, i):
        x, y = self.ds[i]
        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[-1])
            t = self.tf[i]
        else:
            t = self.tn[i]
        return x, y, t.float()

def make_loader(ds, shuffle):
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=NUM_WORKERS, pin_memory=True,
                      persistent_workers=NUM_WORKERS > 0)

@torch.no_grad()
def eval_student(enc, pred, clf, target, test_loader):
    enc.eval(); pred.eval(); clf.eval()
    correct = seen = 0
    for x, y in test_loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            rep = pred(enc(x))
            if target == "featmap":
                rep = torch.flatten(F.adaptive_avg_pool2d(rep, 1), 1)
            logits = clf(rep.float())
        correct += (logits.argmax(1) == y).sum().item(); seen += x.size(0)
    return correct / seen

# %% [markdown]
# ### Configuração de uma execução + registro de resultados
#
# Cada execução é descrita por um `RunConfig`; a assinatura (dataset, professor, aluno,
# alvo, pesos da perda, épocas, semente) identifica a configuração no CSV — rodar a mesma
# célula duas vezes não retreina nada.

# %%
@dataclass
class RunConfig:
    run_id: str
    dataset: str
    teacher: str                  # "resnet50" | "vgg16" | "convnext_tiny" | "scratch"
    student: str
    target: str = "pooled"        # "pooled" | "featmap" | "-" (scratch)
    pred_arch: str = "mlp"        # "mlp" | "linear"
    alpha: float = 1.0            # MSE
    beta: float = 1.0             # CE
    gamma_d: float = 0.0          # RKD-D
    gamma_a: float = 0.0          # RKD-A
    epochs: int = 0               # 0 => EPOCHS_BY_DATASET[dataset]
    seed: int = 42

    def n_epochs(self):
        return self.epochs or EPOCHS_BY_DATASET[self.dataset]

    def sig(self):
        return "|".join(str(v) for v in [
            self.dataset, self.teacher, self.student, self.target, self.pred_arch,
            self.alpha, self.beta, self.gamma_d, self.gamma_a, self.n_epochs(), self.seed])

RESULT_COLS = ["run_id", "sig", "dataset", "teacher", "student", "family", "target",
               "pred_arch", "alpha", "beta", "gamma_d", "gamma_a", "epochs", "seed",
               "acc", "params_M", "gflops", "teacher_acc", "minutes"]

def load_results():
    if os.path.exists(RESULTS_CSV):
        return pd.read_csv(RESULTS_CSV)
    return pd.DataFrame(columns=RESULT_COLS)

def append_result(row):
    df = load_results()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(RESULTS_CSV, index=False)

# %% [markdown]
# ### Laço de treino do aluno
#
# Dois caminhos de dados:
#
# - alvo `pooled` → cache (professor fora do laço; backbone fica na CPU);
# - alvo `featmap` → professor na GPU, alvo calculado on-the-fly (mais lento; o alvo tem
#   dimensão C×49 em vez de C).
#
# `teacher="scratch"` treina o mesmo encoder **sem destilação** (GAP + cabeça linear
# própria, só CE): é a referência que mostra quanto a destilação adiciona.

# %%
def _train_distill(rc):
    data = get_data(rc.dataset)
    T = get_teacher(rc.teacher, rc.dataset)
    set_seed(rc.seed)
    enc = STUDENT_ZOO[rc.student]["make"]().to(DEVICE)
    pred = Predictor(enc.out_channels, T["feat_dim"], target=rc.target,
                     arch=rc.pred_arch).to(DEVICE)
    clf = T["clf"]                                  # congelado, em modo eval

    if rc.target == "pooled":
        loader = make_loader(CachedDistillDataset(data["train_eval"],
                                                  T["train_n"], T["train_f"]), shuffle=True)
        backbone = None
    else:
        loader = make_loader(data["train_aug"], shuffle=True)
        backbone = T["backbone"].to(DEVICE)

    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=LR_STUDENT, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rc.n_epochs())
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    ce = nn.CrossEntropyLoss()

    for ep in range(rc.n_epochs()):
        enc.train(); pred.train()
        agg = dict(mse=0.0, ce=0.0, rkd=0.0, n=0, correct=0)
        t0 = time.time()
        for batch in loader:
            if rc.target == "pooled":
                x, y, t = batch
                x, y, t = x.to(DEVICE, non_blocking=True), y.to(DEVICE), t.to(DEVICE)
            else:
                x, y = batch
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=USE_AMP):
                    t = backbone(x).float()
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                rep = pred(enc(x))
                rep_vec = (torch.flatten(F.adaptive_avg_pool2d(rep, 1), 1)
                           if rc.target == "featmap" else rep)
                logits = clf(rep_vec.float())
            rep_f = rep.float()
            loss_mse = F.mse_loss(rep_f, t)     if rc.alpha > 0 else torch.tensor(0.0, device=DEVICE)
            loss_ce  = ce(logits.float(), y)    if rc.beta  > 0 else torch.tensor(0.0, device=DEVICE)
            loss = rc.alpha * loss_mse + rc.beta * loss_ce
            loss_rkd = torch.tensor(0.0, device=DEVICE)
            if rc.gamma_d > 0 or rc.gamma_a > 0:
                s_vec = rep_vec.float()
                t_vec = (torch.flatten(F.adaptive_avg_pool2d(t, 1), 1)
                         if rc.target == "featmap" else t)
                if rc.gamma_d > 0:
                    loss_rkd = loss_rkd + rc.gamma_d * rkd_distance_loss(s_vec, t_vec)
                if rc.gamma_a > 0:
                    loss_rkd = loss_rkd + rc.gamma_a * rkd_angle_loss(s_vec, t_vec)
                loss = loss + loss_rkd
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            bs = x.size(0)
            agg["mse"] += loss_mse.item() * bs; agg["ce"] += loss_ce.item() * bs
            agg["rkd"] += float(loss_rkd) * bs; agg["n"] += bs
            agg["correct"] += (logits.argmax(1) == y).sum().item()
        sched.step()
        print(f"  [{rc.run_id}] ép. {ep+1}/{rc.n_epochs()} "
              f"mse={agg['mse']/agg['n']:.4f} ce={agg['ce']/agg['n']:.4f} "
              f"rkd={agg['rkd']/agg['n']:.4f} acc_tr={agg['correct']/agg['n']:.4f} "
              f"({time.time()-t0:.0f}s)")

    if backbone is not None:
        T["backbone"] = backbone.cpu()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    acc = eval_student(enc, pred, clf, rc.target, data["test_loader"])
    return enc, pred, acc, T

def _train_scratch(rc):
    """Mesmo encoder, sem professor: GAP + cabeça linear própria, só CE."""
    data = get_data(rc.dataset)
    set_seed(rc.seed)
    enc = STUDENT_ZOO[rc.student]["make"]().to(DEVICE)
    head = nn.Sequential(nn.Dropout(STUDENT_DROPOUT),
                         nn.Linear(enc.out_channels, data["n_classes"])).to(DEVICE)
    loader = make_loader(data["train_aug"], shuffle=True)
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=LR_STUDENT, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rc.n_epochs())
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    ce = nn.CrossEntropyLoss()
    for ep in range(rc.n_epochs()):
        enc.train(); head.train()
        agg = dict(ce=0.0, n=0, correct=0); t0 = time.time()
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                z = torch.flatten(F.adaptive_avg_pool2d(enc(x), 1), 1)
                logits = head(z.float())
            loss = ce(logits.float(), y)
            opt.zero_grad(); scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            agg["ce"] += loss.item() * x.size(0); agg["n"] += x.size(0)
            agg["correct"] += (logits.argmax(1) == y).sum().item()
        sched.step()
        print(f"  [{rc.run_id}] ép. {ep+1}/{rc.n_epochs()} ce={agg['ce']/agg['n']:.4f} "
              f"acc_tr={agg['correct']/agg['n']:.4f} ({time.time()-t0:.0f}s)")
    enc.eval(); head.eval()
    correct = seen = 0
    with torch.no_grad():
        for x, y in data["test_loader"]:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                z = torch.flatten(F.adaptive_avg_pool2d(enc(x), 1), 1)
                logits = head(z.float())
            correct += (logits.argmax(1) == y).sum().item(); seen += x.size(0)
    return enc, head, correct / seen

_BEST_ACC = {}   # (teacher, dataset) -> melhor acc já salva nesta sessão

def run_experiment(rc, force=False):
    """Executa (ou pula, se já existir no CSV) uma configuração e registra o resultado."""
    df = load_results()
    if not force and len(df) and (df["sig"] == rc.sig()).any():
        row = df[df["sig"] == rc.sig()].iloc[-1]
        print(f"[pulado] {rc.run_id}: já executado (acc={row['acc']:.4f})")
        return row
    print(f"\n=== {rc.run_id} | {rc.dataset} | prof={rc.teacher} | aluno={rc.student} | "
          f"alvo={rc.target}/{rc.pred_arch} | α={rc.alpha} β={rc.beta} "
          f"γd={rc.gamma_d} γa={rc.gamma_a} ===")
    t0 = time.time()
    if rc.teacher == "scratch":
        enc, head, acc = _train_scratch(rc)
        params_M = count_params(enc, head) / 1e6
        gflops = measure_gflops([enc])
        teacher_acc = float("nan")
    else:
        enc, pred, acc, T = _train_distill(rc)
        params_M = count_params(enc, pred) / 1e6
        gflops = measure_gflops([enc, pred])
        teacher_acc = T["acc"]
        key = (rc.teacher, rc.dataset)
        if acc > _BEST_ACC.get(key, 0.0):
            _BEST_ACC[key] = acc
            torch.save(dict(student=rc.student, pred_arch=rc.pred_arch, target=rc.target,
                            teacher=rc.teacher, dataset=rc.dataset, acc=acc,
                            enc_state=enc.state_dict(), pred_state=pred.state_dict()),
                       os.path.join(BEST_DIR, f"best_{rc.teacher}_{rc.dataset}.pt"))
            print(f"  [salvo] melhor aluno até agora para ({rc.teacher}, {rc.dataset})")
    minutes = (time.time() - t0) / 60
    row = dict(run_id=rc.run_id, sig=rc.sig(), dataset=rc.dataset, teacher=rc.teacher,
               student=rc.student, family=STUDENT_ZOO[rc.student]["family"],
               target=rc.target, pred_arch=rc.pred_arch, alpha=rc.alpha, beta=rc.beta,
               gamma_d=rc.gamma_d, gamma_a=rc.gamma_a, epochs=rc.n_epochs(), seed=rc.seed,
               acc=acc, params_M=params_M, gflops=gflops, teacher_acc=teacher_acc,
               minutes=minutes)
    append_result(row)
    print(f"==> {rc.run_id}: acc={acc:.4f} | {params_M:.2f}M params | "
          f"{gflops:.2f} GFLOPs | {minutes:.1f} min")
    del enc
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return row

# %% [markdown]
# ## 7. Teste estrutural rápido (CPU, sem download de pesos)
#
# Antes de gastar GPU: constrói cada professor (pesos aleatórios) e cada aluno, verifica
# formas (`C×7×7`), os dois predictors e as perdas RKD. Custa segundos.

# %%
RUN_STRUCT_TEST = True
if RUN_STRUCT_TEST:
    x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    for tname in TEACHERS:
        bb, fd = build_teacher_backbone(tname, pretrained=False)
        with torch.no_grad():
            fm = bb(x)
        assert fm.shape == (2, fd, 7, 7), (tname, fm.shape)
        print(f"  professor {tname:>14}: featmap {tuple(fm.shape)} ok")
        del bb
    for sname, spec in STUDENT_ZOO.items():
        enc = spec["make"]()
        with torch.no_grad():
            fm = enc(x)
        assert fm.shape[1] == enc.out_channels and fm.shape[2] == 7, (sname, fm.shape)
        for tgt, shape_ok in [("pooled", (2, 2048)), ("featmap", (2, 2048, 7, 7))]:
            for arch in ["mlp", "linear"]:
                pred = Predictor(enc.out_channels, 2048, target=tgt, arch=arch)
                with torch.no_grad():
                    out = pred(fm)
                assert out.shape == shape_ok, (sname, tgt, arch, out.shape)
        print(f"  aluno {sname:>18}: C={enc.out_channels:>3}, "
              f"{count_params(enc)/1e6:5.2f}M params (encoder) ok")
        del enc
    a, b = torch.randn(8, 64), torch.randn(8, 64)
    print(f"  RKD-D={rkd_distance_loss(a, b).item():.4f} | "
          f"RKD-A={rkd_angle_loss(a, b).item():.4f}  (valores >0 em vetores aleatórios)")
    print("Teste estrutural: tudo ok.")

# %% [markdown]
# ## 8. E1 — Qual professor transfere melhor? (Q1)
#
# Aluno de referência fixo (**MiniResNet-M**, alvo `pooled`, α=β=1) e professor variando.
# A tabela final compara, por dataset: linear-probe do professor (teto) × acurácia do
# aluno destilado. Interpretação esperada: professores com C menor (VGG: 512) dão um alvo
# de regressão mais fácil, mas sua representação pode ser menos rica; o contraste entre
# os três responde a Q1.
#
# *Custo*: a primeira execução de cada professor constrói o cache (alguns minutos no
# CIFAR; ~1 min no STL).

# %%
REF_STUDENT = "MiniResNet-M"

RUN_E1 = True
if RUN_E1:
    for ds in DATASETS_USED:
        for t in TEACHERS:
            run_experiment(RunConfig(run_id=f"E1-{t}-{ds}", dataset=ds,
                                     teacher=t, student=REF_STUDENT))

# %%
# Escolha do melhor professor com base na tabela E1 (ajuste após rodar!):
BEST_TEACHER = "resnet50"

df = load_results()
e1 = df[df.run_id.str.startswith("E1")]
if len(e1):
    display(e1.pivot_table(index="teacher", columns="dataset",
                           values=["acc", "teacher_acc"]).round(4))

# %% [markdown]
# ## 9. E2 — O que o aluno deve prever? (Q2)
#
# `pooled` (vetor C-d) vs `featmap` (mapa C×7×7), com professor e aluno fixos. O alvo
# `featmap` carrega estrutura espacial (sinal mais rico, espírito FitNets), mas tem
# dimensão 49× maior e obriga o professor a rodar no laço (sem cache) — compare acurácia
# **e** tempo (`minutes` no CSV).

# %%
RUN_E2 = True
if RUN_E2:
    for ds in DATASETS_USED:
        run_experiment(RunConfig(run_id=f"E2-featmap-{BEST_TEACHER}-{ds}", dataset=ds,
                                 teacher=BEST_TEACHER, student=REF_STUDENT,
                                 target="featmap"))

df = load_results()
e2 = df[(df.teacher == BEST_TEACHER) & (df.student == REF_STUDENT) &
        (df.alpha == 1.0) & (df.beta == 1.0) & (df.gamma_d == 0.0) &
        (df.pred_arch == "mlp") & (df.target.isin(["pooled", "featmap"]))]
if len(e2):
    display(e2.pivot_table(index="target", columns="dataset",
                           values=["acc", "minutes"]).round(4))

# %% [markdown]
# ## 10. E3 — Melhores arquiteturas do aluno (Q3)
#
# Todo o zoológico — agora incluindo a **escada de capacidade S → XL** — contra os **três
# professores**, alvo `pooled`. Rodar a varredura para cada professor é o que permite
# entregar a *"best student architecture for each teacher"* pedida no comando (antes só a
# ResNet-50 era varrida; VGG-16 e ConvNeXt só tinham o aluno de referência do E1).
#
# Inclui também o predictor `linear` para o aluno de referência: a cabeça MLP→C domina os
# parâmetros dos alunos pequenos, então essa variante testa o ganho real da cabeça grande.
#
# *Custo:* a grade fica grande (3 professores × 2 datasets × ~13 alunos). O CSV deduplica
# por assinatura, então execuções já feitas (p.ex. a varredura da ResNet-50) são puladas
# — dá para rodar por partes. Para pular as variantes mais caras, encurte `E3_STUDENTS`.

# %%
RUN_E3 = True
E3_TEACHERS = TEACHERS            # varredura de arquiteturas para os 3 professores (Q3 por professor)
E3_STUDENTS = list(STUDENT_ZOO)   # subconjunto opcional: encurte p/ pular variantes L/XL caras
if RUN_E3:
    for ds in DATASETS_USED:
        for t in E3_TEACHERS:
            for s in E3_STUDENTS:
                run_experiment(RunConfig(run_id=f"E3-{t}-{s}-{ds}", dataset=ds,
                                         teacher=t, student=s))
            run_experiment(RunConfig(run_id=f"E3-{t}-predlinear-{ds}", dataset=ds,
                                     teacher=t, student=REF_STUDENT,
                                     pred_arch="linear"))

# %% [markdown]
# ## 11. E4 — Função de perda (Q4) + baseline sem destilação
#
# Com professor/aluno/alvo fixos:
#
# | Config | Interpretação |
# |---|---|
# | α=1, β=0 | só imitação (destilação "logit-free") — a CE entra apenas na avaliação |
# | α=0, β=1 | só rótulos pela cabeça congelada do professor |
# | α=1, β=1 | combinação padrão (E1) |
# | α=10, β=1 | reequilíbrio: MSE (~0,06) passa a pesar tanto quanto a CE (~1) |
# | *scratch* | mesmo encoder sem professor algum — quanto vale a destilação? |

# %%
RUN_E4 = True
if RUN_E4:
    for (a, b, tag) in [(1.0, 0.0, "soMSE"), (0.0, 1.0, "soCE"), (10.0, 1.0, "MSE10")]:
        run_experiment(RunConfig(run_id=f"E4-{tag}-cifar10", dataset="cifar10",
                                 teacher=BEST_TEACHER, student=REF_STUDENT,
                                 alpha=a, beta=b))
    for ds in DATASETS_USED:
        run_experiment(RunConfig(run_id=f"E4-scratch-{ds}", dataset=ds,
                                 teacher="scratch", student=REF_STUDENT,
                                 target="-", pred_arch="-", alpha=0.0, beta=1.0))

# %% [markdown]
# ## 12. E5 — Literatura: destilação relacional (Q5)
#
# Adicionamos os termos do RKD (Park et al., 2019) sobre os vetores pooled. Pesos
# iniciais γd=10, γa=20 (ordem de grandeza ajustada à escala das nossas perdas; o artigo
# usa 25/50 em metric learning). Duas variantes: RKD **somado** a MSE+CE e RKD **no
# lugar** do MSE (CE mantida).

# %%
RUN_E5 = True
if RUN_E5:
    run_experiment(RunConfig(run_id="E5-mse-ce-rkd-cifar10", dataset="cifar10",
                             teacher=BEST_TEACHER, student=REF_STUDENT,
                             gamma_d=10.0, gamma_a=20.0))
    run_experiment(RunConfig(run_id="E5-ce-rkd-cifar10", dataset="cifar10",
                             teacher=BEST_TEACHER, student=REF_STUDENT,
                             alpha=0.0, gamma_d=10.0, gamma_a=20.0))

# %% [markdown]
# ## 13. E6 — Extensão: destilação semi-supervisionada no STL-10
#
# **Motivação (vinda dos resultados E1–E5):** no STL-10 todos os alunos decoram as 5 000
# imagens rotuladas (acc de treino 94–100%) e a destilação não supera o *from scratch*.
# Mas o termo MSE **não precisa de rótulo** — o alvo é só a representação do professor
# congelado. O STL-10 traz 100 000 imagens *unlabeled* que até aqui não usamos.
#
# **Esquema:** nada é substituído — a CE continua exatamente nas mesmas 5 000 rotuladas;
# o MSE passa a treinar também nas 100k sem rótulo. Um único loader mistura os dois
# conjuntos (rotuladas repetidas 4× para ~17% de cada lote ter rótulo; sem rótulo ⇒
# `y = −1` e a CE é mascarada). Teste idêntico ⇒ comparação justa. O *from scratch* não
# tem como usar essas imagens — este é o cenário clássico onde a destilação deve vencer.
#
# **Custo:** cache do professor nas 100k (1× só, ~10 min, ~800 MB) + ~30 min por execução.

# %%
from torch.utils.data import ConcatDataset

def get_unlabeled_cache(tname):
    """Features pooled (normal + flip) do professor nas 100k imagens unlabeled do STL-10."""
    path = os.path.join(CACHE_DIR, f"{tname}_stl10_unlabeled.pt")
    if os.path.exists(path):
        blob = torch.load(path, map_location="cpu", weights_only=True)
        print(f"[unlabeled {tname}] cache carregado {tuple(blob['u_n'].shape)}")
        return blob["u_n"], blob["u_f"]
    T = get_teacher(tname, "stl10")
    _, eval_tf = build_transforms()
    unlab = datasets.STL10("./data", split="unlabeled", download=True, transform=eval_tf)
    loader = DataLoader(unlab, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)
    backbone = T["backbone"].to(DEVICE)
    t0 = time.time()
    u_n, _ = _pooled_pass(backbone, loader)
    u_f, _ = _pooled_pass(backbone, loader, flip=True)
    T["backbone"] = backbone.cpu()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    print(f"[unlabeled {tname}] cache {tuple(u_n.shape)} em {(time.time()-t0)/60:.1f} min")
    torch.save(dict(u_n=u_n, u_f=u_f), path)
    return u_n, u_f

def run_semisup_stl10(student=None, teacher=None, alpha=1.0, beta=1.0,
                      gamma_d=0.0, gamma_a=0.0, epochs=10, labeled_repeat=4,
                      seed=42, force=False):
    """Treina o aluno com MSE nas 5k+100k imagens e CE só nas 5k rotuladas."""
    student = student or REF_STUDENT
    teacher = teacher or BEST_TEACHER
    run_id = (f"E6-{student}-a{alpha:g}-b{beta:g}" +
              ("-rkd" if (gamma_d > 0 or gamma_a > 0) else "") +
              (f"-seed{seed}" if seed != 42 else ""))
    sig = "|".join(str(v) for v in ["stl10+u", teacher, student, "pooled", "mlp",
                                    alpha, beta, gamma_d, gamma_a, epochs, seed,
                                    labeled_repeat])
    df = load_results()
    if not force and len(df) and (df["sig"] == sig).any():
        row = df[df["sig"] == sig].iloc[-1]
        print(f"[pulado] {run_id}: já executado (acc={row['acc']:.4f})")
        return row
    print(f"\n=== {run_id} | stl10+unlabeled | prof={teacher} | α={alpha} β={beta} "
          f"γd={gamma_d} γa={gamma_a} ===")
    data = get_data("stl10")
    T = get_teacher(teacher, "stl10")
    u_n, u_f = get_unlabeled_cache(teacher)
    _, eval_tf = build_transforms()
    unlab = datasets.STL10("./data", split="unlabeled", download=True, transform=eval_tf)
    lab_ds = CachedDistillDataset(data["train_eval"], T["train_n"], T["train_f"])
    unl_ds = CachedDistillDataset(unlab, u_n, u_f)
    loader = make_loader(ConcatDataset([lab_ds] * labeled_repeat + [unl_ds]), shuffle=True)

    set_seed(seed)
    enc = STUDENT_ZOO[student]["make"]().to(DEVICE)
    pred = Predictor(enc.out_channels, T["feat_dim"], target="pooled").to(DEVICE)
    clf = T["clf"]
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()),
                            lr=LR_STUDENT, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    ce = nn.CrossEntropyLoss()
    t_start = time.time()
    for ep in range(epochs):
        enc.train(); pred.train()
        agg = dict(mse=0.0, ce=0.0, n=0, n_lab=0, correct=0)
        t0 = time.time()
        for x, y, t in loader:
            x, y, t = x.to(DEVICE, non_blocking=True), y.to(DEVICE), t.to(DEVICE)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                rep = pred(enc(x))
                logits = clf(rep.float())
            rep_f = rep.float()
            loss_mse = F.mse_loss(rep_f, t)
            loss = alpha * loss_mse
            agg["mse"] += loss_mse.item() * x.size(0)
            mask = y >= 0
            if beta > 0 and mask.any():
                loss_ce = ce(logits[mask].float(), y[mask])
                loss = loss + beta * loss_ce
                agg["ce"] += loss_ce.item() * mask.sum().item()
                agg["correct"] += (logits[mask].argmax(1) == y[mask]).sum().item()
                agg["n_lab"] += mask.sum().item()
            if gamma_d > 0:
                loss = loss + gamma_d * rkd_distance_loss(rep_f, t)
            if gamma_a > 0:
                loss = loss + gamma_a * rkd_angle_loss(rep_f, t)
            opt.zero_grad(); scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            agg["n"] += x.size(0)
        sched.step()
        print(f"  [{run_id}] ép. {ep+1}/{epochs} mse={agg['mse']/agg['n']:.4f} "
              f"ce={agg['ce']/max(agg['n_lab'],1):.4f} "
              f"acc_tr_rot={agg['correct']/max(agg['n_lab'],1):.4f} "
              f"({time.time()-t0:.0f}s)")
    acc = eval_student(enc, pred, clf, "pooled", data["test_loader"])
    minutes = (time.time() - t_start) / 60
    row = dict(run_id=run_id, sig=sig, dataset="stl10+u", teacher=teacher, student=student,
               family=STUDENT_ZOO[student]["family"], target="pooled", pred_arch="mlp",
               alpha=alpha, beta=beta, gamma_d=gamma_d, gamma_a=gamma_a, epochs=epochs,
               seed=seed, acc=acc, params_M=count_params(enc, pred) / 1e6,
               gflops=measure_gflops([enc, pred]), teacher_acc=T["acc"], minutes=minutes)
    append_result(row)
    key = (teacher, "stl10+u")
    if acc > _BEST_ACC.get(key, 0.0):
        _BEST_ACC[key] = acc
        torch.save(dict(student=student, pred_arch="mlp", target="pooled", teacher=teacher,
                        dataset="stl10+u", acc=acc, enc_state=enc.state_dict(),
                        pred_state=pred.state_dict()),
                   os.path.join(BEST_DIR, f"best_{teacher}_stl10semisup.pt"))
    print(f"==> {run_id}: acc={acc:.4f} | {minutes:.1f} min")
    del enc, pred
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return row

# %%
RUN_E6 = True
if RUN_E6:
    run_semisup_stl10(alpha=1.0,  beta=1.0)                        # receita padrão + 100k sem rótulo
    run_semisup_stl10(alpha=10.0, beta=1.0)                        # MSE reequilibrado
    run_semisup_stl10(student="PlainNet-S", alpha=10.0, beta=1.0)  # vencedor supervisionado do STL

# %%
# Comparação direta no STL-10: supervisionado (E1/E3/E4) × semi-supervisionado (E6)
df = load_results()
stl = df[df.dataset.isin(["stl10", "stl10+u"])]
if len(stl):
    cols = ["run_id", "dataset", "teacher", "student", "alpha", "beta", "gamma_d", "acc"]
    display(stl[cols].sort_values("acc", ascending=False).round(4).head(15))

# %% [markdown]
# ## 14. E7 — Confirmações (Q1 e Q4)
#
# Execuções curtas que fecham as duas pontas soltas dos blocos anteriores:
#
# - **Q1:** no E1, o aluno destilado da VGG foi o melhor no CIFAR-10 (88,3%) apesar do
#   pior linear probe (84,4%) — a representação dela é a mais fácil de imitar (MSE final
#   0,011 vs 0,055 da ResNet-50). Mas as receitas melhoradas (α=10, RKD) só foram testadas
#   na ResNet-50. Aqui aplicamos as mesmas receitas à VGG: se baterem os 89,0%, o "melhor
#   professor" de ponta a ponta é a VGG.
# - **Q4:** α=10 e RKD nunca foram testados no STL-10; e o resultado surpreendente do
#   PlainNet-S no STL (72,6%, o aluno menos overfitado) merece uma 2ª semente.

# %%
RUN_E7 = True
if RUN_E7:
    # Q1 — melhores receitas no professor VGG (CIFAR-10):
    run_experiment(RunConfig(run_id="E7-vgg16-MSE10-cifar10", dataset="cifar10",
                             teacher="vgg16", student=REF_STUDENT, alpha=10.0))
    run_experiment(RunConfig(run_id="E7-vgg16-rkd-cifar10", dataset="cifar10",
                             teacher="vgg16", student=REF_STUDENT,
                             gamma_d=10.0, gamma_a=20.0))
    # Q4 — receitas melhoradas no STL-10:
    run_experiment(RunConfig(run_id="E7-MSE10-stl10", dataset="stl10",
                             teacher=BEST_TEACHER, student=REF_STUDENT, alpha=10.0))
    run_experiment(RunConfig(run_id="E7-rkd-stl10", dataset="stl10",
                             teacher=BEST_TEACHER, student=REF_STUDENT,
                             gamma_d=10.0, gamma_a=20.0))
    # Robustez — 2ª semente do PlainNet-S no STL-10:
    run_experiment(RunConfig(run_id="E7-PlainNet-seed43-stl10", dataset="stl10",
                             teacher=BEST_TEACHER, student="PlainNet-S", seed=43))

# %% [markdown]
# ## 15. Consolidação — tabelas e gráficos por pergunta

# %%
import matplotlib.pyplot as plt

df = load_results()
if len(df) == 0:
    print("Nenhum resultado ainda — rode os blocos E1–E7.")
else:
    display(df.sort_values(["dataset", "acc"], ascending=[True, False])
              .drop(columns=["sig"]).round(4))

# %%
# Q1 — professor × dataset (aluno e teto do professor)
e1 = df[df.run_id.str.startswith("E1")]
if len(e1):
    fig, axes = plt.subplots(1, len(DATASETS_USED), figsize=(11, 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, DATASETS_USED):
        sub = e1[e1.dataset == ds]
        xs = np.arange(len(sub))
        ax.bar(xs - 0.2, sub["teacher_acc"] * 100, width=0.4, label="professor (linear probe)")
        ax.bar(xs + 0.2, sub["acc"] * 100, width=0.4, label="aluno destilado")
        ax.set_xticks(xs); ax.set_xticklabels(sub["teacher"], rotation=15)
        ax.set_title(f"Q1 — {ds}"); ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Acurácia (%)"); axes[0].legend()
    plt.tight_layout(); plt.show()

# %%
# Q3 — curva custo × desempenho dos alunos para o professor de referência (+ scratch + professor)
# (a varredura E3 agora cobre os 3 professores; aqui fixamos BEST_TEACHER p/ a leitura ficar limpa)
e3 = df[(df.run_id.str.startswith("E3") & (df.teacher == BEST_TEACHER)) |
        df.run_id.str.startswith("E4-scratch")]
if len(e3):
    fams = sorted(e3["family"].unique())
    cmap = {f: c for f, c in zip(fams, plt.cm.tab10.colors)}
    fig, axes = plt.subplots(1, len(DATASETS_USED), figsize=(13, 5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, DATASETS_USED):
        sub = e3[e3.dataset == ds]
        for _, r in sub.iterrows():
            scratch = r["teacher"] == "scratch"
            ax.scatter(r["gflops"], r["acc"] * 100, s=70,
                       color=cmap[r["family"]], marker="x" if scratch else "o")
            label = r["student"] + (" (scratch)" if scratch else
                                    " (lin)" if r["pred_arch"] == "linear" else "")
            ax.annotate(label, (r["gflops"], r["acc"] * 100),
                        textcoords="offset points", xytext=(5, 4), fontsize=7)
        t_rows = df[(df.run_id.str.startswith("E1")) & (df.dataset == ds) &
                    (df.teacher == BEST_TEACHER)]
        if len(t_rows) and BEST_TEACHER in TEACHER_COST:
            ax.scatter(TEACHER_COST[BEST_TEACHER]["gflops"],
                       t_rows.iloc[0]["teacher_acc"] * 100, s=180, marker="*",
                       color="black", label=f"professor ({BEST_TEACHER})")
        ax.set_xscale("log")
        ax.set_xlabel("GFLOPs por imagem (log)"); ax.set_title(f"Q3 — {ds}")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Acurácia no teste (%)"); axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.show()

# %%
# Q3 — melhor aluno por professor (entregável "best student architecture for each teacher")
e3all = df[df.run_id.str.startswith("E3")]
if len(e3all):
    idx = e3all.groupby(["teacher", "dataset"])["acc"].idxmax()
    best_per_teacher = (e3all.loc[idx, ["teacher", "dataset", "student", "family",
                                        "pred_arch", "acc", "params_M", "gflops"]]
                              .sort_values(["teacher", "dataset"]).round(4))
    print("Melhor aluno por (professor, dataset) — varredura E3:")
    display(best_per_teacher)

# %%
# Estudo de escala (Q3 + pedido "redes maiores"): acurácia × capacidade SÓ do encoder.
# O params_M do CSV inclui a cabeça de projeção →C, que infla com out_channels e mascara o
# tamanho real do encoder; aqui medimos params/GFLOPs apenas do encoder de cada aluno.
_ENC_COST = {}
def encoder_cost(sname):
    if sname not in _ENC_COST:
        enc = STUDENT_ZOO[sname]["make"]()
        _ENC_COST[sname] = (count_params(enc) / 1e6, measure_gflops([enc]))
        del enc
    return _ENC_COST[sname]

LADDER_FAMILIES = ["artesanal-separável", "artesanal-residual", "artesanal-plana"]
SIZE_ORDER = {"S": 0, "M": 1, "L": 2, "XL": 3}
e3_mlp = df[df.run_id.str.startswith("E3") & (df.pred_arch == "mlp") &
            (df.teacher == BEST_TEACHER)]
if len(e3_mlp):
    rows = []
    for s in STUDENT_ZOO:
        if STUDENT_ZOO[s]["family"] not in LADDER_FAMILIES:
            continue
        ep, eg = encoder_cost(s)
        size = s.split("-")[-1]
        for ds in DATASETS_USED:
            sub = e3_mlp[(e3_mlp.student == s) & (e3_mlp.dataset == ds)]
            acc = float(sub["acc"].max()) if len(sub) else float("nan")
            rows.append(dict(family=STUDENT_ZOO[s]["family"], student=s, size=size,
                             size_ord=SIZE_ORDER.get(size, 9), enc_params_M=round(ep, 3),
                             enc_gflops=round(eg, 3), dataset=ds, acc=round(acc, 4)))
    ladder = pd.DataFrame(rows).sort_values(["family", "size_ord", "dataset"])
    print(f"Escada de capacidade do aluno (professor={BEST_TEACHER}, alvo pooled):")
    display(ladder.drop(columns=["size_ord"]))
    fig, axes = plt.subplots(1, len(DATASETS_USED), figsize=(12, 4.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, DATASETS_USED):
        for fam in LADDER_FAMILIES:
            d = ladder[(ladder.family == fam) & (ladder.dataset == ds)].sort_values("enc_params_M")
            if len(d):
                ax.plot(d["enc_params_M"], d["acc"] * 100, marker="o", label=fam)
                for _, r in d.iterrows():
                    ax.annotate(r["size"], (r["enc_params_M"], r["acc"] * 100),
                                textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_xlabel("Params do encoder (M)"); ax.set_title(f"Escala do aluno — {ds}")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Acurácia (%)"); axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.show()

# %%
# Q2, Q4 e Q5 — tabelas comparativas
base = df[(df.teacher == BEST_TEACHER) & (df.student == REF_STUDENT)]
q2 = base[(base.alpha == 1.0) & (base.beta == 1.0) & (base.gamma_d == 0.0) &
          (base.pred_arch == "mlp")]
if len(q2):
    print("Q2 — alvo da previsão:")
    display(q2.pivot_table(index="target", columns="dataset",
                           values=["acc", "minutes"]).round(4))

q4 = df[(df.dataset == "cifar10") & (df.student == REF_STUDENT) &
        (df.target.isin(["pooled", "-"])) & (df.gamma_d == 0.0) &
        (df.pred_arch.isin(["mlp", "-"]))]
if len(q4):
    print("Q4 — ablação da perda (CIFAR-10):")
    display(q4[["run_id", "teacher", "alpha", "beta", "acc"]]
            .sort_values("acc", ascending=False).round(4))

q5 = df[(df.dataset == "cifar10") & (df.student == REF_STUDENT) &
        (df.target == "pooled") &
        ((df.gamma_d > 0) | ((df.alpha == 1.0) & (df.beta == 1.0)))]
if len(q5):
    print("Q5 — efeito do RKD (CIFAR-10):")
    display(q5[["run_id", "alpha", "beta", "gamma_d", "gamma_a", "acc"]]
            .sort_values("acc", ascending=False).round(4))

# %% [markdown]
# ## 16. Melhores alunos por professor (entregável do comando)
#
# O comando pede *"the best student architecture for each teacher"*. A célula abaixo lista
# os checkpoints salvos em `./best_students/` (atualizados automaticamente sempre que uma
# execução bate o recorde do par professor×dataset). Como o E3 agora varre o zoológico
# inteiro (incluindo a escada S → XL) para os **três professores**, o melhor aluno de cada
# professor sai dessa varredura — a tabela "melhor aluno por professor" da seção de
# consolidação resume a escolha, e os checkpoints abaixo são os pesos correspondentes.

# %%
for f in sorted(os.listdir(BEST_DIR)):
    blob = torch.load(os.path.join(BEST_DIR, f), map_location="cpu", weights_only=True)
    print(f"{f}: aluno={blob['student']} ({blob['target']}/{blob['pred_arch']}) "
          f"acc={blob['acc']:.4f}")

# %% [markdown]
# ## 17. Respostas às perguntas do comando (preencher com os números das tabelas acima)
#
# - **Q1 (professor):** comparar a coluna `acc` da tabela E1 — o melhor professor não é
#   necessariamente o de maior linear-probe: um espaço latente menor (VGG, C=512) é mais
#   fácil de imitar (ver MSE final por professor nos logs do E1); E7 fecha a questão
#   aplicando as melhores receitas também à VGG.
# - **Q2 (alvo):** tabela Q2 — além da acurácia, reportar o custo (coluna `minutes`):
#   `featmap` dá sinal espacial mais rico, mas o alvo é 49× maior e o treino fica bem
#   mais caro por não permitir cache.
# - **Q3 (arquitetura):** gráfico custo×desempenho — comparar famílias com orçamento
#   semelhante (residual vs separável vs plana), o efeito do predictor `linear` e onde as
#   baselines da literatura caem; reportar a economia (×) em parâmetros e GFLOPs frente
#   ao professor. Usar a tabela "melhor aluno por professor" (E3 nos 3 professores) e a
#   **escada de capacidade** (acc × params do encoder, S → XL) para responder se aumentar
#   a rede do aluno realmente melhora a imitação — e a partir de que tamanho satura.
# - **Q4 (perda):** tabela Q4 — só MSE vs só CE vs combinações vs *scratch*. A distância
#   entre *scratch* e qualquer variante destilada é o "valor da destilação" (deve ser
#   maior no STL-10, onde há só 5 000 rótulos).
# - **Q5 (literatura):** tabela Q5 — RKD preserva a *estrutura relacional* do espaço do
#   professor em vez de (ou além de) casar pontos individuais; discutir ganho/empate e o
#   custo extra (O(B²) por lote).
# - **E6 (extensão):** comparar no STL-10 o melhor supervisionado × *from scratch* × E6
#   semi-supervisionado. Se o E6 vencer, a conclusão do relatório ganha o argumento
#   central: a destilação vale mais quando há imagens abundantes **sem rótulo** — o
#   professor congelado transfere o prior da ImageNet por elas, e o baseline sem professor
#   não tem como usá-las.
#
# **Sugestões para o relatório:** repetir as configurações-chave com 3 sementes
# (`seed` no `RunConfig`; média ± desvio); reportar também latência medida de inferência;
# qualitativos — matriz de confusão do melhor aluno vs professor e t-SNE/UMAP das
# representações (aluno × professor) para visualizar o alinhamento dos espaços.
#
# (fim do script — v3, varredura E3 nos 3 professores + escada de capacidade do aluno)
