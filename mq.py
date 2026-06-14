#!/usr/bin/env python3
import os
import sys
import logging

# Suppress noisy third-party version banners in CLI output.
os.environ["POLARS_FMT_NO_VERSION"] = "1"

import rich_click as click
from rich.console import Console
from rich.logging import RichHandler
from rich.traceback import install as rich_traceback_install
rich_traceback_install(show_locals=True)

click.rich_click.COMMAND_GROUPS = {
    "mq": [
        {
            "name": "Download model and tokenizer",
            "commands": ["download_mq"],
        },
        {
            "name": "Pre-process data",
            "commands": ["assemble", "get_input", "tokenize"],
        },
        {
            "name": "Finetune MethylQUEEN",
            "commands": ["collect_ftdata","finetune"],
        },
        {
            "name": "Use MethylQUEEN to predict",
            "commands": ["infer", "infer_pipe"],
        },
    ]
}

# Configure Rich logging for all CLI subcommands.
logging.basicConfig(
    level="INFO",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, show_path=False) if 'RichHandler' in globals() else logging.StreamHandler()]
)

logging.getLogger("polars").setLevel(logging.WARNING)
logging.getLogger("torch").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)

log = logging.getLogger("mq")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

@click.group(name="mq")
def cli():
    """MQ: Command Line Tool for Methylation Sequencing Analysis."""
    pass

from commands.assemble import assemble_cmd
from commands.get_input import get_input_cmd
from commands.collect_ftdata import collect_ftdata_cmd
from commands.download_mq import download_mq_cmd
from commands.tokenize import tokenize_cmd
from commands.finetune import finetune_cmd
from commands.infer import infer_cmd
from commands.infer_pipe import infer_pipe_cmd

cli.add_command(assemble_cmd)
cli.add_command(get_input_cmd)
cli.add_command(collect_ftdata_cmd)
cli.add_command(download_mq_cmd)
cli.add_command(tokenize_cmd)
cli.add_command(finetune_cmd)
cli.add_command(infer_cmd)
cli.add_command(infer_pipe_cmd)

if __name__ == "__main__":
    cli()
