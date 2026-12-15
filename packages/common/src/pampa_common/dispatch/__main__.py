"""``python -m pampa_common.dispatch``: the dispatcher's command line."""

import sys

from pampa_common.dispatch.cli import main

main(sys.argv[1:])
