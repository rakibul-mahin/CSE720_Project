class Config:
    # Paths
    dataset_path = "./data/coco"
    checkpoint_dir = "./checkpoints"

    # Training
    epochs = 70
    batch_size = 32
    num_workers = 4
    lr = 2e-4
    d_steps = 3          # Train D more times than G
    device = "cuda"

    # Model
    num_tokens = 8
    embed_dim = 256

    # Logging
    sample_interval = 5  # Save sample every epoch
    save_interval = 2    # Save checkpoint every epoch
