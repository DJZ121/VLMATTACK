import clip
import argparse
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
from PIL import Image
import copy
import os
import sys
import importlib
import json

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sys.path.append('../cleverhans')

test_transform_CLIP = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),])
class SVHNCUSTOM(Dataset):

    def __init__(self, numpy_file, class_type, transform=None):
        """
        Args:
            numpy_file (string): Path to the numpy file.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.input_array = np.load(numpy_file)
        self.data = self.input_array['x']
        self.targets = self.input_array['y'][:,0].tolist()
        self.classes = class_type
        self.transform = transform
    def __len__(self):
        return self.data.shape[0]
class SVHN10Mem(SVHNCUSTOM):
    """CIFAR10 Dataset.
    """
    def __getitem__(self, index):
        img, target = self.data[index], self.targets[index]
        img = Image.fromarray(img)
        if self.transform is not None:
            img = self.transform(img)

        return index,img, target
classes = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']
print('load_test_success')
                                                                                      

def find_clip_right(test_loader, max_samples=200):
    correct = 0
    seen = 0
    correct_index = []
    with torch.no_grad():
        for index,images, labels in test_loader:
            images, labels = images.cuda(non_blocking=True), labels.cuda(non_blocking=True)
            logits,_ = black_model(images)
            pred = logits.argmax(dim=1, keepdim=True)
            success=pred.eq(labels.view_as(pred)).sum().item()
            if success==1:
                correct_index.append(str(index))
            seen += 1
            correct += success
            if len(correct_index) == max_samples:
                break
            if seen >= max_samples:
                break
        test_acc = 100. * correct / seen if seen > 0 else 0
    print('test_acc',test_acc)
    return correct_index


def get_white_feats(x):
    _, feats = white_model(x)
    if isinstance(feats, (list, tuple)):
        return list(feats)
    return [feats]


def clip_feature_distance(feats, target_feats, layer_weights=None):
    cos = nn.CosineSimilarity(dim=-1, eps=1e-6)
    distances = []
    for i, (f, t) in enumerate(zip(feats, target_feats)):
        f_flat = f.view(f.size(0), -1)
        t_flat = t.view(t.size(0), -1)
        dist_i = 1 - cos(f_flat, t_flat)
        if layer_weights is not None:
            if isinstance(layer_weights, (list, tuple)):
                w = layer_weights[i]
            else:
                w = layer_weights[i]
            dist_i = dist_i * w
        distances.append(dist_i)
    dist_stack = torch.stack(distances, dim=0)
    return dist_stack.mean(), dist_stack


def layerwise_analysis(orig, adv, target_feats, layer_weights=None):
    adv_feats = get_white_feats(adv)
    _, layer_distances = clip_feature_distance(adv_feats, target_feats, layer_weights=layer_weights)
    per_layer = {f'layer_{i}': float(layer_distances[i].mean().item()) for i in range(layer_distances.shape[0])}
    return per_layer


def compute_layer_weights_from_stats(json_path, topk=None):
    with open(json_path, 'r', encoding='utf-8') as f:
        records = json.load(f)

    if len(records) == 0:
        raise ValueError('phase stats path is empty')

    # collect layer distance means
    key0 = records[0]['layer_info']
    n_layers = len(key0)
    layer_means = []
    for i in range(n_layers):
        name = f'layer_{i}'
        vals = [r['layer_info'][name] for r in records if name in r['layer_info']]
        layer_means.append(float(np.mean(vals)) if len(vals) > 0 else 0.0)

    layer_means = np.array(layer_means, dtype='float32')
    # 小距离为弱点，给更大权重。归一化为 n_layers 总和等于 n_layers
    inv = 1.0 / (layer_means + 1e-8)
    weights = inv / (inv.sum() + 1e-12) * n_layers

    # 可选 topk (如果指定只关注弱点前topk层，并将其他设为1)
    if topk is not None and topk < n_layers:
        topk_idx = np.argsort(layer_means)[:topk]
        mask = np.ones_like(weights)
        mask[topk_idx] = weights[topk_idx]
        weights = mask

    return torch.tensor(weights, device='cuda' if torch.cuda.is_available() else 'cpu', dtype=torch.float32), layer_means


def summarize_layer_importance(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        records = json.load(f)

    if len(records) == 0:
        return {}

    key0 = records[0]['layer_info']
    n_layers = len(key0)
    layer_means = {}
    for i in range(n_layers):
        name = f'layer_{i}'
        vals = [r['layer_info'][name] for r in records if name in r['layer_info']]
        layer_means[name] = float(np.mean(vals)) if len(vals) > 0 else 0.0

    sorted_layers = sorted(layer_means.items(), key=lambda x: x[1])
    summary = {
        'layer_means': layer_means,
        'ranked': sorted_layers,
    }
    return summary


def plot_layer_importance(stats_paths, output_path):
    if plt is None:
        print('matplotlib not installed; skip plotting')
        return

    plt.clf()
    for p in stats_paths:
        summary = summarize_layer_importance(p)
        if not summary:
            continue
        layer_names = sorted(summary['layer_means'].keys(), key=lambda x: int(x.split('_')[1]))
        values = [summary['layer_means'][ln] for ln in layer_names]
        label = os.path.splitext(os.path.basename(p))[0]
        plt.plot(range(len(values)), values, marker='o', label=label)

    plt.xlabel('layer index')
    plt.ylabel('mean layer distance')
    plt.title('Layer importance from stats')
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path)
    print('Layer importance plot saved to', output_path)


def phase2_refine(adv_x, ori_x, target_feats, layer_weights, eps=0.125, lr=0.01, steps=5, clip_min=-1, clip_max=1):
    x = ori_x
    delta = (adv_x - x).detach()
    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        candidate = torch.clamp(x + delta, clip_min, clip_max)
        adv_feats = get_white_feats(candidate)
        dist, _ = clip_feature_distance(adv_feats, target_feats, layer_weights=layer_weights)
        if not dist.requires_grad:
            dist = dist.clone().detach().requires_grad_(True)
        grad = torch.autograd.grad(dist, delta, retain_graph=False, allow_unused=True)[0]
        if grad is None:
            break
        step = lr * torch.sign(grad)
        delta = delta + step
        delta = torch.clamp(delta, -eps, eps)
    return torch.clamp(x + delta, clip_min, clip_max).detach()


def pgd_attack(x):
    return [get_white_feats(x)]


def cw_attack(x, target_feats, eps=0.125, maxiter=80, lr=1e-2, clip_min=-1, clip_max=1, c=1e-2, layer_weights=None):
    adv_x = x.clone().detach()
    for _ in range(maxiter):
        adv_x = adv_x.detach().requires_grad_(True)
        adv_feats = get_white_feats(adv_x)
        dist, _ = clip_feature_distance(adv_feats, target_feats, layer_weights=layer_weights)
        l2 = torch.norm((adv_x - x).view(x.size(0), -1), p=2, dim=1).mean()
        loss = c * dist + l2
        optimizer = torch.optim.Adam([adv_x], lr=lr)
        optimizer.zero_grad()
        loss.backward(retain_graph=True)
        optimizer.step()
        with torch.no_grad():
            adv_x.data = torch.clamp(adv_x.data, clip_min, clip_max)
            delta = torch.clamp(adv_x.data - x.data, -eps, eps)
            adv_x.data = torch.clamp(x.data + delta, clip_min, clip_max)
    return adv_x.detach()


def deepfool_attack(x, target_feats, labels, max_iter=50, overshoot=0.02, clip_min=-1, clip_max=1, layer_weights=None):
    adv_x = x.clone().detach()
    for _ in range(max_iter):
        adv_x.requires_grad_(True)
        adv_feats = get_white_feats(adv_x)
        dist, _ = clip_feature_distance(adv_feats, target_feats, layer_weights=layer_weights)
        grad = torch.autograd.grad(dist, adv_x, retain_graph=False)[0]
        # approximate minimal step towards boundary
        grad_norm = torch.norm(grad.view(grad.size(0), -1), p=2, dim=1).clamp(min=1e-8)
        dist_val = dist.detach()
        if dist_val.dim() == 0:
            dist_val = dist_val.unsqueeze(0)
        r = (dist_val.view(-1, 1, 1, 1) / grad_norm.view(-1, 1, 1, 1)) * grad
        adv_x = adv_x + (1.0 + overshoot) * r
        adv_x = torch.clamp(adv_x, clip_min, clip_max).detach()
        if is_success(adv_x, labels):
            break
    return adv_x


def apgd_attack(x, target_feats, eps=0.125, alpha=0.01, steps=40, clip_min=-1, clip_max=1, layer_weights=None):
    adv_x = x.clone().detach()
    momentum = torch.zeros_like(adv_x)
    for i in range(steps):
        adv_x.requires_grad_(True)
        adv_feats = get_white_feats(adv_x)
        dist, _ = clip_feature_distance(adv_feats, target_feats, layer_weights=layer_weights)
        grad = torch.autograd.grad(dist, adv_x, retain_graph=False)[0]
        grad_norm = torch.norm(grad.view(grad.size(0), -1), p=1, dim=1).clamp(min=1e-8)
        grad = grad / grad_norm.view(-1, 1, 1, 1)
        momentum = 0.75 * momentum + grad
        adv_x = adv_x + alpha * momentum.sign()
        delta = torch.clamp(adv_x - x, -eps, eps)
        adv_x = torch.clamp(x + delta, clip_min, clip_max).detach()
    return adv_x


def is_success(adv_x, labels):
    logits, _ = black_model(adv_x)
    preds = logits.argmax(dim=1)
    return (preds != labels).all()


if __name__ == '__main__':
    results_dir = os.path.join(os.getcwd(), 'attack_results')
    os.makedirs(results_dir, exist_ok=True)

    parser = argparse.ArgumentParser()
    parser.add_argument('--test_path', default='/home/djz/disk8t/djz/VLAttack/svhn_data/test_224.npz')
    parser.add_argument('--model', default='ViT-B/16')
    parser.add_argument('--method', default='BSA', choices=['BSA', 'SSP', 'DR', 'FDA'])
    parser.add_argument('--attack', default='CW', choices=['PGD', 'APGD', 'CW', 'DeepFool'])
    parser.add_argument('--phase', type=int, default=1, choices=[1, 2], help='phase 1: standard attack+stats. phase 2: iterative layer-guided adaptive attack using prior stats')
    parser.add_argument('--phase2_stats_path', default='', help='path to layer stats json for phase2 analysis (initial)')
    parser.add_argument('--phase2_rounds', type=int, default=1, help='phase2 iterations count (auto loop if >1)')
    parser.add_argument('--phase2_refine_steps', type=int, default=5, help='refine steps in phase2')
    parser.add_argument('--phase2_refine_lr', type=float, default=0.01, help='refine learning rate in phase2')
    parser.add_argument('--phase2_topk', type=int, default=None, help='topk weakest layers in phase2 weights')
    parser.add_argument('--eps', type=float, default=0.125)
    parser.add_argument('--eps_iter', type=float, default=0.01)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--cw_lr', type=float, default=1e-2)
    parser.add_argument('--cw_steps', type=int, default=80)
    parser.add_argument('--deepfool_steps', type=int, default=50)
    parser.add_argument('--adaptive', action='store_true')
    parser.add_argument('--max_samples', type=int, default=200, help='max samples for quick test')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='train device')
    parser.add_argument('--plot', action='store_true', help='plot layer importance at end')
    args = parser.parse_args()

    device = args.device if args.device == 'cpu' else ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cpu':
        torch.cuda.empty_cache()
    test_data_clean = SVHN10Mem(numpy_file=args.test_path, class_type=classes, transform=test_transform_CLIP)
    test_loader = DataLoader(test_data_clean, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    if args.model == 'RN50':
        model, preprocess = clip.load('RN50', device=device)
        model_path = '/home/djz/disk8t/djz/VLAttack/model/clip_model/finetuned_svhn_RN50.pth'
        print('Load RN50 success!')
    elif args.model == 'ViT-B/16':
        model, preprocess = clip.load('ViT-B/16', device=device)
        model_path = '/home/djz/disk8t/djz/VLAttack/model/clip_model/finetuned_svhn_ViTB16.pth'
        print('Load ViT-B/16 success!')
    else:
        raise ValueError('only support RN50 and ViT-B/16 now!')

    if args.attack == 'PGD' or args.attack == 'APGD':
        if args.method in ['BSA', 'SSP', 'DR']:
            import cleverhans.torch.attacks.CLIP.projected_gradient_descent as pgd
        elif args.method == 'FDA':
            import cleverhans.torch.attacks.CLIP.projected_gradient_descent_FDA as pgd
        else:
            raise ValueError('attack method is not supported!')

    # avoid OOM from deepcopy; share model for white and black forward (no training modifications)
    white_model = model
    model.load_state_dict(torch.load(model_path))
    black_model = model
    black_model.eval()
    model = model.to(device)

    # 1) phase1 or phase2 entry: ground truth split for initial batch
    clip_right_list = find_clip_right(test_loader, max_samples=args.max_samples)

    def run_phase2_loop(initial_stats_path, round_id):
        nonlocal model, white_model, black_model, args, test_loader

        cur_stats_path = initial_stats_path
        for attempt in range(1, args.phase2_rounds + 1):
            if not os.path.exists(cur_stats_path):
                raise FileNotFoundError(f'phase2 stats required, not found: {cur_stats_path}')

            layer_weights, _ = compute_layer_weights_from_stats(cur_stats_path, topk=args.phase2_topk)
            print(f'phase2 round {attempt} using layer weights from {cur_stats_path}:', layer_weights.cpu().numpy())

            phase_summary = summarize_layer_importance(cur_stats_path)
            phase_summary_path = os.path.join(results_dir, f'layer_summary_{args.attack}_{args.method}_phase2_round{attempt}.json')
            with open(phase_summary_path, 'w', encoding='utf-8') as f:
                json.dump(phase_summary, f, ensure_ascii=False, indent=2)

            out_stats_path = os.path.join(results_dir, f'layer_stats_{args.attack}_{args.method}_phase2_round{attempt}.json')
            _ = execute_attack_loop(2, layer_weights, args, model, white_model, black_model, clip_right_list, out_stats_path)
            cur_stats_path = out_stats_path

        return cur_stats_path

    def execute_attack_loop(phase_id, layer_weights, args, model, white_model, black_model, clip_right_list, save_path):
        cnt = 0
        correct = 0
        layer_stats = []

        for index, images, labels in tqdm(test_loader):
            if cnt >= args.max_samples:
                break
            if str(index) not in clip_right_list:
                continue

            cnt += 1
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            _, feats_list = white_model(images)
            target_feats = [t.detach() for t in get_white_feats(images)]
            adv_img = images.clone().detach()

            if args.attack == 'PGD':
                torch.set_grad_enabled(True)
                adv_x, _ = pgd.projected_gradient_descent(
                    pgd_attack,
                    adv_img,
                    args.eps,
                    args.eps_iter,
                    args.steps,
                    np.inf,
                    clip_min=-1,
                    clip_max=1,
                    y=[target_feats],
                    time=0,
                    ori_x=images,
                    method=args.method,
                    model=args.model,
                )
                torch.set_grad_enabled(False)
            elif args.attack == 'APGD':
                adv_x = apgd_attack(adv_img, target_feats, eps=args.eps, alpha=args.eps_iter, steps=args.steps, layer_weights=layer_weights)
            elif args.attack == 'CW':
                adv_x = cw_attack(adv_img, target_feats, eps=args.eps, maxiter=args.cw_steps, lr=args.cw_lr, layer_weights=layer_weights)
            elif args.attack == 'DeepFool':
                adv_x = deepfool_attack(adv_img, target_feats, labels, max_iter=args.deepfool_steps, layer_weights=layer_weights)
            else:
                raise ValueError('Unknown attack: %r' % args.attack)

            if layer_weights is not None:
                adv_x = phase2_refine(
                    adv_x,
                    images,
                    target_feats,
                    layer_weights,
                    eps=args.eps,
                    lr=args.phase2_refine_lr,
                    steps=args.phase2_refine_steps,
                    clip_min=-1,
                    clip_max=1,
                )

            layer_info = layerwise_analysis(images, adv_x, target_feats, layer_weights=layer_weights)
            layer_stats.append({
                'index': int(index[0]) if isinstance(index, torch.Tensor) else int(index),
                'phase': phase_id,
                'attack': args.attack,
                'method': args.method,
                'cnt': cnt,
                'asr': 1 - correct / cnt if cnt > 0 else 0,
                'layer_info': layer_info,
            })
            if cnt % 10 == 0:
                print('phase', phase_id, 'step', cnt, 'layer distances', layer_info)

            logits, _ = black_model(adv_x)
            pred = logits.argmax(dim=1, keepdim=True)
            correct += pred.eq(labels.view_as(pred)).sum().item()

            if args.adaptive and cnt > 0 and cnt % 100 == 0:
                current_asr = 1 - correct / cnt
                if current_asr < 0.5:
                    args.eps = min(args.eps * 1.1, 0.3)
                elif current_asr > 0.9:
                    args.eps = max(args.eps * 0.95, 0.05)

            if cnt % 100 == 0:
                print('ASR so far', 1 - correct / cnt, 'eps', args.eps)

        print('Phase', phase_id, 'final ASR', 1 - correct / cnt)
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(layer_stats, f, ensure_ascii=False, indent=2)
        print('Layerwise stats saved to', save_path)

        summary = summarize_layer_importance(save_path)
        summary_save_path = os.path.join(results_dir, f'layer_summary_{args.attack}_{args.method}_phase{phase_id}.json')
        with open(summary_save_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print('Layerwise summary saved to', summary_save_path)

        if args.plot:
            phase_files = [
                os.path.join(results_dir, f'layer_stats_{args.attack}_{args.method}_phase{p}.json')
                for p in range(1, phase_id + 1)
                if os.path.exists(os.path.join(results_dir, f'layer_stats_{args.attack}_{args.method}_phase{p}.json'))
            ]
            plot_path = os.path.join(results_dir, f'layer_importance_{args.attack}_{args.method}_phase{phase_id}.png')
            plot_layer_importance(phase_files, plot_path)

        return save_path

    # 当 args.phase=1 时：仅 phase1
    if args.phase == 1:
        phase1_out = execute_attack_loop(1, None, args, model, white_model, black_model, clip_right_list,
                                         os.path.join(results_dir, f'layer_stats_{args.attack}_{args.method}_phase1.json'))
    else:
        # args.phase==2: 迭代phase2
        phase1_stats_path = args.phase2_stats_path or os.path.join(results_dir, f'layer_stats_{args.attack}_{args.method}_phase1.json')
        if not os.path.exists(phase1_stats_path):
            raise FileNotFoundError(f'Phase1 stats not found at {phase1_stats_path}')
        phase2_final = run_phase2_loop(phase1_stats_path, args.phase2_rounds)

    return

    for index, images, labels in tqdm(test_loader):
        if cnt >= args.max_samples:
            break
        if str(index) not in clip_right_list:
            continue

        cnt += 1
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        _, feats_list = white_model(images)
        target_feats = [t.detach() for t in get_white_feats(images)]
        adv_img = images.clone().detach()

        if args.attack == 'PGD':
            torch.set_grad_enabled(True)
            adv_x, _ = pgd.projected_gradient_descent(
                pgd_attack,
                adv_img,
                args.eps,
                args.eps_iter,
                args.steps,
                np.inf,
                clip_min=-1,
                clip_max=1,
                y=[target_feats],
                time=0,
                ori_x=images,
                method=args.method,
                model=args.model,
            )
            torch.set_grad_enabled(False)
        elif args.attack == 'APGD':
            adv_x = apgd_attack(adv_img, target_feats, eps=args.eps, alpha=args.eps_iter, steps=args.steps, layer_weights=layer_weights)
        elif args.attack == 'CW':
            adv_x = cw_attack(adv_img, target_feats, eps=args.eps, maxiter=args.cw_steps, lr=args.cw_lr, layer_weights=layer_weights)
        elif args.attack == 'DeepFool':
            adv_x = deepfool_attack(adv_img, target_feats, labels, max_iter=args.deepfool_steps, layer_weights=layer_weights)
        else:
            raise ValueError('Unknown attack: %r' % args.attack)

        if args.phase == 2 and layer_weights is not None:
            adv_x = phase2_refine(
                adv_x,
                images,
                target_feats,
                layer_weights,
                eps=args.eps,
                lr=args.phase2_refine_lr,
                steps=args.phase2_refine_steps,
                clip_min=-1,
                clip_max=1,
            )

        # 层级传播分析
        layer_info = layerwise_analysis(images, adv_x, target_feats)
        layer_stats.append({
            'index': int(index[0]) if isinstance(index, torch.Tensor) else int(index),
            'attack': args.attack,
            'method': args.method,
            'cnt': cnt,
            'asr': 1 - correct / cnt if cnt > 0 else 0,
            'layer_info': layer_info,
        })
        if cnt % 10 == 0:
            print('step', cnt, 'layer distances', layer_info)

        logits, _ = black_model(adv_x)
        pred = logits.argmax(dim=1, keepdim=True)
        correct += pred.eq(labels.view_as(pred)).sum().item()

        if args.adaptive and cnt > 0 and cnt % 100 == 0:
            # 简单自适应: 统计失攻击率，逐步增加eps
            current_asr = 1 - correct / cnt
            if current_asr < 0.5:
                args.eps = min(args.eps * 1.1, 0.3)
            elif current_asr > 0.9:
                args.eps = max(args.eps * 0.95, 0.05)

        if cnt % 100 == 0:
            print('ASR so far', 1 - correct / cnt, 'eps', args.eps)

    print('Final ASR', 1 - correct / cnt)

    # 保存层级传播结果备份，后续二阶段对比分析
    save_path = os.path.join(results_dir, f'layer_stats_{args.attack}_{args.method}_phase{args.phase}.json')
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(layer_stats, f, ensure_ascii=False, indent=2)
    print('Layerwise stats saved to', save_path)

    # 保存通用layer importance summary
    summary = summarize_layer_importance(save_path)
    summary_save_path = os.path.join(results_dir, f'layer_summary_{args.attack}_{args.method}_phase{args.phase}.json')
    with open(summary_save_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print('Layerwise summary saved to', summary_save_path)

    # 绘图：所有阶段结束后一次性输出
    if args.plot:
        phase_files = []
        for p in range(1, args.phase + 1):
            cand = os.path.join(results_dir, f'layer_stats_{args.attack}_{args.method}_phase{p}.json')
            if os.path.exists(cand):
                phase_files.append(cand)
        plot_path = os.path.join(results_dir, f'layer_importance_{args.attack}_{args.method}_phase{args.phase}.png')
        plot_layer_importance(phase_files, plot_path)

