
import argparse
import numpy as np
import torch
import torch.optim as optim
from pathlib import Path
from models import Model
from dataloader import load_data, load_out_t
from utils import (
    get_logger,
    get_evaluator,
    set_seed,
    get_training_config,
    check_writable,
    check_readable,
)
from train_and_eval import distill_run_transductive

def get_args():
    parser = argparse.ArgumentParser(
        description="RankSplit distillation (student MLP)"
    )
    parser.add_argument("--device", type=int, default=-1, help="CUDA device, -1 means CPU")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--log_level",
        type=int,
        default=20,
        help="Logger levels for run {10: DEBUG, 20: INFO, 30: WARNING}",
    )
    parser.add_argument(
        "--console_log",
        action="store_true",
        help="Set to True to display log info in console",
    )
    parser.add_argument(
        "--output_path", type=str, default="outputs", help="Path to save outputs"
    )
    parser.add_argument(
        "--num_exp", type=int, default=1, help="Repeat how many experiments (seeds 0..num_exp-1)"
    )
    parser.add_argument(
        "--eval_interval", type=int, default=1, help="Evaluate once per how many epochs"
    )
    parser.add_argument(
        "--save_results",
        action="store_true",
        help="Set to True to save the loss curves and the trained model",
    )

    """Dataset"""
    parser.add_argument("--dataset", type=str, default="cora", help="Dataset")
    parser.add_argument("--data_path", type=str, default="./data", help="Path to data")
    parser.add_argument(
        "--labelrate_train",
        type=int,
        default=20,
        help="How many labeled data per class as train set",
    )
    parser.add_argument(
        "--labelrate_val",
        type=int,
        default=30,
        help="How many labeled data per class in valid set",
    )
    parser.add_argument(
        "--split_idx",
        type=int,
        default=0,
        help="For Non-Homo datasets only, one of [0,1,2,3,4]",
    )

    """Model"""
    parser.add_argument(
        "--model_config_path",
        type=str,
        default="./train.conf.yaml",
        help="Path to model configuration",
    )
    parser.add_argument("--teacher", type=str, default="SAGE", help="Teacher model")
    parser.add_argument("--student", type=str, default="MLP", help="Student model")
    parser.add_argument(
        "--num_layers", type=int, default=2, help="Student model number of layers"
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=64,
        help="Student model hidden layer dimensions",
    )
    parser.add_argument("--dropout_ratio", type=float, default=0)
    parser.add_argument(
        "--norm_type", type=str, default="none", help="One of [none, batch, layer]"
    )

    """SAGE specific"""
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument(
        "--fan_out",
        type=str,
        default="5,5",
        help="Number of samples for each layer in SAGE. Length = num_layers",
    )
    parser.add_argument(
        "--num_workers", type=int, default=0, help="Number of workers for sampler"
    )

    """Optimization"""
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument(
        "--max_epoch", type=int, default=500, help="Evaluate once per how many epochs"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=50,
        help="Early stop is the score on validation set does not improve for how many epochs",
    )

    """Distillation"""
    parser.add_argument(
        "--out_t_path", type=str, default="outputs", help="Path to load teacher outputs"
    )
    parser.add_argument(
        "--kd_loss",
        type=str,
        default=None,
        choices=["ranksplit", "kl"],
        help="Distillation loss: 'ranksplit' (the method) or 'kl' (GLNN baseline). "
        "Default: the value in train.conf.yaml.",
    )
    parser.add_argument(
        "--kd_temperature",
        type=float,
        default=None,
        help="Softmax temperature of the distillation loss (default: 1.0)",
    )
    parser.add_argument(
        "--lamb",
        type=float,
        default=None,
        help="Hard-label weight in [0, 1]: CE weight = lamb, distillation weight = 1 - lamb. "
        "0 = pure soft-label distillation (all baseline comparisons).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Weight of the Over-Target term.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="Weight of the Below-Target term.",
    )
    parser.add_argument(
        "--distill_target",
        type=str,
        default=None,
        choices=["true", "pseudo"],
        help="Target class used by the loss for the distilled nodes: 'pseudo' = "
        "ground-truth class for the labeled train nodes and the teacher's top-1 "
        "class for the unlabeled nodes (the setting of the paper); 'true' = "
        "ground-truth labels of train+val+test (label-dependent protocol). "
        "Default: the value in train.conf.yaml.",
    )

    args = parser.parse_args()
    return args

LOSS_ARG_NAMES = (
    "kd_loss",
    "kd_temperature",
    "lamb",
    "alpha",
    "beta",
    "distill_target",
)

def run(args):
    set_seed(args.seed)
    if torch.cuda.is_available() and args.device >= 0:
        device = torch.device("cuda:" + str(args.device))
    else:
        device = "cpu"

    output_dir = Path.cwd().joinpath(
        args.output_path,
        "transductive",
        args.dataset,
        f"{args.teacher}_{args.student}",
        f"seed_{args.seed}",
    )
    out_t_dir = Path.cwd().joinpath(
        args.out_t_path,
        "transductive",
        args.dataset,
        args.teacher,
        f"seed_{args.seed}",
    )
    args.output_dir = output_dir

    check_writable(output_dir, overwrite=False)
    check_readable(out_t_dir)

    logger = get_logger(output_dir.joinpath("log"), args.console_log, args.log_level)
    logger.info(f"output_dir: {output_dir}")
    logger.info(f"out_t_dir: {out_t_dir}")

    """ Load data and model config """
    g, labels, idx_train, idx_val, idx_test = load_data(
        args.dataset,
        args.data_path,
        split_idx=args.split_idx,
        seed=args.seed,
        labelrate_train=args.labelrate_train,
        labelrate_val=args.labelrate_val,
    )

    logger.info(f"Total {g.number_of_nodes()} nodes.")
    logger.info(f"Total {g.number_of_edges()} edges.")

    feats = g.ndata["feat"]
    args.feat_dim = g.ndata["feat"].shape[1]
    args.label_dim = labels.int().max().item() + 1

    """ Model config """
    conf = {}
    if args.model_config_path is not None:
        conf = get_training_config(args.model_config_path, args.student, args.dataset)
    conf = dict(args.__dict__, **conf)

    for key in LOSS_ARG_NAMES:
        if getattr(args, key, None) is not None:
            conf[key] = getattr(args, key)
    conf["kd_loss"] = str(conf.get("kd_loss") or "ranksplit").lower()
    if conf["kd_loss"] not in ("ranksplit", "kl"):
        raise ValueError(
            f"Unknown kd_loss {conf['kd_loss']!r}; choose 'ranksplit' or 'kl'."
        )
    conf["distill_target"] = str(conf.get("distill_target") or "pseudo").lower()
    conf["device"] = device

    logger.info(f"conf: {conf}")
    logger.info(
        f"Distillation loss: kd_loss={conf['kd_loss']}, "
        f"alpha={conf['alpha']}, beta={conf['beta']}, "
        f"T={conf['kd_temperature']}, lamb={conf['lamb']}, "
        f"distill_target={conf['distill_target']}"
    )

    """ Model init """
    model = Model(conf)
    optimizer = optim.Adam(
        model.parameters(), lr=conf["learning_rate"], weight_decay=conf["weight_decay"]
    )
    criterion_l = torch.nn.NLLLoss()
    evaluator = get_evaluator(conf["dataset"])

    """ Load teacher model output """
    out_t = load_out_t(out_t_dir)
    logger.debug(
        f"teacher score on train data: {evaluator(out_t[idx_train], labels[idx_train])}"
    )
    logger.debug(
        f"teacher score on val data: {evaluator(out_t[idx_val], labels[idx_val])}"
    )
    logger.debug(
        f"teacher score on test data: {evaluator(out_t[idx_test], labels[idx_test])}"
    )

    """ Data split and run """
    loss_and_score = []
    idx_l = idx_train
    idx_t = torch.cat([idx_train, idx_val, idx_test])
    distill_indices = (idx_l, idx_t, idx_val, idx_test)

    out, score_val, score_test = distill_run_transductive(
        conf,
        model,
        feats,
        labels,
        out_t,
        distill_indices,
        criterion_l,
        evaluator,
        optimizer,
        logger,
        loss_and_score,
    )
    score_lst = [score_test]

    logger.info(
        f"num_layers: {conf['num_layers']}. hidden_dim: {conf['hidden_dim']}. dropout_ratio: {conf['dropout_ratio']}"
    )
    logger.info(f"# params {sum(p.numel() for p in model.parameters())}")

    """ Saving student outputs """
    out_np = out.detach().cpu().numpy()
    np.savez(output_dir.joinpath("out"), out_np)

    """ Saving loss curve and model """
    if args.save_results:
        loss_and_score = np.array(loss_and_score)
        np.savez(output_dir.joinpath("loss_and_score"), loss_and_score)
        torch.save(model.state_dict(), output_dir.joinpath("model.pth"))

    return score_lst

def repeat_run(args):
    scores = []
    for seed in range(args.num_exp):
        args.seed = seed
        scores.append(run(args))
    scores_np = np.array(scores)
    return scores_np.mean(axis=0), scores_np.std(axis=0)

def main():
    args = get_args()
    if args.num_exp == 1:
        score = run(args)
        score_str = "".join([f"{s : .4f}\t" for s in score])
    else:
        score_mean, score_std = repeat_run(args)
        score_str = "".join(
            [f"{s : .4f}\t" for s in score_mean] + [f"{s : .4f}\t" for s in score_std]
        )

    with open(args.output_dir.parent.joinpath("exp_results"), "a+") as f:
        f.write(f"{score_str}\n")

    print(score_str)

if __name__ == "__main__":
    main()
