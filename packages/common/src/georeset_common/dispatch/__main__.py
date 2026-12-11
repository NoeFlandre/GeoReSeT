"""``python -m georeset_common.dispatch``: the dispatcher's command line."""

import sys

from georeset_common.dispatch.cli import main

main(sys.argv[1:])
