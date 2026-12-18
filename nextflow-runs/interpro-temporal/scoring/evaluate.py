"""One JSON request on stdin, one result on stdout."""
import argparse
import json
import sys
import core

commands = {name: getattr(core, name) for name in
            "rank transfer additions tune apply delta score contrast".split()}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    fn = commands[parser.parse_args().command]
    print(json.dumps(fn(**json.load(sys.stdin)), allow_nan=False, sort_keys=True))
