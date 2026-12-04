"""Installed command entry points."""

def train_main():
    from .train import cli
    cli()

def predict_main():
    from .predict import main
    main()

def prepare_esmc_features_main():
    from .prepare_esmc_features import main
    main()
