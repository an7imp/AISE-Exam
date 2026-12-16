"""Due encoder configurabili con fine-tuning separato per panoramiche e mappe."""

from pathlib import Path

import torch

from .config import check_training_config, load_config
from .dual_model import DualEncoderModel, embedding_features, stage_modules
from .train_finetune import argument_parser, check_args, run_training


DEFAULT_DUAL_CONFIG = Path(__file__).with_name("config_dual.json")
COMMON_KEYS = ("batch_size", "num_workers", "epochs", "patience", "eval_batch_size",
               "image_batch_size", "positives", "random_negatives", "hard_negatives",
               "encoder_lr", "weight_decay", "benchmark_steps", "benchmark_warmup")
MODEL_KEYS = ("panorama_encoder", "map_encoder", "panorama_stages", "map_stages",
              "panorama_weights", "map_weights", "embedding_dim")


def parse_config():
    parser = argument_parser(__doc__, dino=False)
    parser.add_argument("--panorama-encoder", help="Nome timm dell'encoder delle panoramiche")
    parser.add_argument("--map-encoder", help="Nome timm dell'encoder delle mappe")
    parser.add_argument("--panorama-stages", help="Stadi: last:N, all, none oppure stem,0,1,...,head")
    parser.add_argument("--map-stages", help="Stadi: last:N, all, none oppure stem,0,1,...,head")
    parser.add_argument("--embedding-dim", type=int, help="Dimensione comune delle proiezioni")
    parser.add_argument("--panorama-weights", type=Path, help="State dict locale senza classificatore")
    parser.add_argument("--map-weights", type=Path, help="State dict locale senza classificatore")
    parser.add_argument("--list-stages", action="store_true", help="Mostra gli stadi senza download o training")
    # Il JSON decide i default; il terminale sovrascrive soltanto i valori espliciti.
    parser.set_defaults(config=DEFAULT_DUAL_CONFIG,
                        **{key: None for key in (*COMMON_KEYS, "projection_lr")})
    args = parser.parse_args()
    cfg = load_config(args.config)
    defaults = dict(batch_size=8, num_workers=4, epochs=30, patience=5, eval_batch_size=16,
                    image_batch_size=32, positives=4, random_negatives=8, hard_negatives=8,
                    encoder_lr=1e-5, weight_decay=.01, benchmark_steps=0, benchmark_warmup=3)
    for key in COMMON_KEYS:
        value = getattr(args, key)
        cfg[key] = cfg.get(key, defaults[key]) if value is None else value
        setattr(args, key, cfg[key])
    for key in MODEL_KEYS:
        value = getattr(args, key)
        if value is not None:
            cfg[key] = str(value) if isinstance(value, Path) else value
    if args.projection_lr is not None:
        cfg["learning_rate"] = args.projection_lr
    args.projection_lr = cfg["learning_rate"]
    for key in ("panorama_weights", "map_weights"):
        # Percorsi nel JSON relativi al JSON; opzioni CLI relative alla directory corrente.
        if cfg.get(key) is not None:
            value = getattr(args, key)
            path = value if value is not None else Path(args.config).resolve().parent / cfg[key]
            cfg[key] = str(Path(path).resolve())
    cfg.update(model_type="dual_encoder", validate=True, early_stopping_metric="patch_accuracy_5",
               batchnorm_running_stats="frozen")
    check_args(parser, args)
    check_training_config(cfg)
    return args, cfg


def main():
    args, cfg = parse_config()
    torch.manual_seed(cfg["seed"])
    if torch.cuda.is_available():
        torch.set_num_threads(1)
    model = DualEncoderModel(cfg, pretrained=not args.list_stages)
    if args.list_stages:
        for label, encoder, selected in (("panoramiche", model.pano_encoder, model.panorama_stages),
                                         ("mappe", model.map_encoder, model.map_stages)):
            name = cfg["panorama_encoder"] if label == "panoramiche" else cfg["map_encoder"]
            print(f"{label}: {name} | feature {embedding_features(encoder)}")
            for stage, modules in stage_modules(encoder).items():
                count = sum(p.numel() for module in modules for p in module.parameters())
                print(f"  {stage:>4}: {count:>10,} parametri | "
                      f"{'allenabile' if stage in selected else 'congelato'}")
        return
    metadata = dict(independent_encoders=True,
                    trainable_panorama_encoder_parameters=sum(p.numel() for p in model.pano_encoder.parameters()
                                                              if p.requires_grad),
                    trainable_map_encoder_parameters=sum(p.numel() for p in model.map_encoder.parameters()
                                                         if p.requires_grad),
                    resolved_panorama_stages=model.panorama_stages, resolved_map_stages=model.map_stages,
                    total_parameters=sum(p.numel() for p in model.parameters()))
    print(f"Encoder indipendenti | panoramiche: {model.panorama_stages or 'congelato'} | "
          f"mappe: {model.map_stages or 'congelato'}", flush=True)
    detail = "p" + "-".join(model.panorama_stages or ["none"]) + "_m" + "-".join(model.map_stages or ["none"])
    run_training(model, cfg, args, run_name="dual", run_detail=detail, metadata=metadata)


if __name__ == "__main__":
    main()
