"""Shared TwinDrive scheduling arguments, also used by the pipeline wrapper."""


def add_schedule(parser, default_epochs):
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--epochs", type=int, default=default_epochs,
                        help="Epoch budget if --max-updates is omitted")
    budget.add_argument("--max-updates", type=int, help="Successful optimizer updates, across epochs")
    parser.add_argument("--val-every-updates", type=int,
                        help="Validation interval in update mode (default 548, plus the final update)")
    parser.add_argument("--seed", type=int, default=42, help="Model, sampler and augmentation seed")


def validate_schedule(parser, args):
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if args.batch_size < 1 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers nonnegative")
    if args.max_updates is not None:
        args.epochs = None
        if args.val_every_updates is None:
            args.val_every_updates = 548
        if args.max_updates < 1 or args.val_every_updates < 1:
            parser.error("Update budget and validation interval must be positive")
    elif args.val_every_updates is not None:
        parser.error("--val-every-updates requires --max-updates")
    elif args.epochs < 1:
        parser.error("--epochs must be positive")
