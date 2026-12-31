"""``python -m harvest_integrations.dds``: the broker's DDS mapping.

    generate --output <file>    write it (what the dds-mapping service does)
    generate --check            only say whether it can be written
    show                        the topics, one per line
    verify --broker <url>       is this what the broker has loaded?
    health --broker <url>       which link from ROS 2 to the broker works?
    command --lamp on|off       test stack only: send the sandbox's command and
                                wait for its answer (key in HARVEST_DDS_SANDBOX_KEY)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

from ..fiware.client import ContextBrokerClient, ContextBrokerError
from . import health, manifest, mapping, sandbox, values


def _arguments(argv: Optional[List[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m harvest_integrations.dds",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("generate", "show", "verify", "health", "command"))
    parser.add_argument("--domain", type=int, default=int(os.environ.get("ROS_DOMAIN_ID") or 42),
                        help="DDS domain; must be the ROS_DOMAIN_ID of the ROS 2 nodes")
    parser.add_argument("--profile", default=os.environ.get("HARVEST_CONFIG_PROFILE") or None,
                        help="the launch's configuration overlay")
    parser.add_argument("--sandbox", action="store_true",
                        default=os.environ.get("HARVEST_DDS_SANDBOX") == "1",
                        help="also map the test stack's command and its acknowledgement")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--broker", default=os.environ.get("ORION_URL") or "http://127.0.0.1:1026")
    parser.add_argument("--lamp", choices=("on", "off"), default="on")
    parser.add_argument("--id", help="command id; repeat it to try the same command again")
    parser.add_argument("--wait", type=float, default=5.0, help="seconds to wait for the answer")
    return parser.parse_args(argv)


def _command(args: argparse.Namespace) -> int:
    """One authorized command to the sandbox's lamp, through the broker."""
    order = sandbox.command(os.environ.get(sandbox.KEY_ENV, ""), f"lamp_{args.lamp}",
                            command_id=args.id)
    broker = ContextBrokerClient(args.broker)
    target, answer = (f"{manifest.URN}{kind}:main" for kind in (
        manifest.SANDBOX_COMMAND, manifest.SANDBOX_ACK))
    try:
        # The broker passes on what stands in value.data, and nothing else.
        broker.patch_attrs(target, {"command": {"type": "Property",
                                                "value": {"data": json.dumps(order)}}})
        end = time.monotonic() + args.wait
        while time.monotonic() < end:
            found = broker.query_entities(manifest.SANDBOX_ACK)
            for entity in found:
                sample = values.read(values.attribute(entity, "ack"))
                reply = values.document(sample.data) if sample else None
                if entity.get("id") == answer and reply \
                        and reply.get("command_id") == order["command_id"] \
                        and reply.get("answered_at", 0) >= order["issued_at"]:
                    print(json.dumps(reply))
                    return 0 if reply.get("result") in ("executed", "duplicate") else 1
            time.sleep(0.05)
    except ContextBrokerError as exc:
        print(f"The broker did not take the command: {exc}", file=sys.stderr)
        return 1
    print(f"No answer to command {order['command_id']}.", file=sys.stderr)
    return 1


def main(argv: Optional[List[str]] = None) -> int:
    args = _arguments(argv)
    if args.action == "command":
        return _command(args)
    try:
        fleet = mapping.installed_fleet(profile=args.profile)
        document = mapping.document(args.domain, fleet, sandbox=args.sandbox)
    except mapping.MappingError as exc:
        print("The mapping cannot be generated:", file=sys.stderr)
        for problem in exc.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    topics = document["dds"]["ngsild"]["topics"]
    summary = (f"{len(topics)} topics, domain {args.domain}, {len(fleet.tractors)} tractors, "
               f"{len(fleet.chargers)} chargers, digest {mapping.digest(topics)}")
    if args.action == "show":
        print(summary)
        for row in manifest.expand(fleet, sandbox=args.sandbox):
            print(f"{row.topic}  {row.entry.message}  ->  {row.entity_id}  {row.entry.attribute}")
        return 0
    if args.action == "verify":
        loaded = health.loaded_mapping(args.broker)
        state, detail = health.compare(topics, loaded)
        print(f"{state}: {detail}")
        return 0 if state == "ok" else 1
    if args.action == "health":
        report = health.document(ContextBrokerClient(args.broker), topics)
        for link in report["links"]:
            print(f"{link['name']:8s} {'ok' if link['ok'] else 'NO' if link['ok'] is False else '-':3s}"
                  f" {link['detail']}")
        print(f"{report['state']}: {report['message']}")
        return 0 if report["state"] in ("arriving", "recorded") else 1
    if args.check or args.output is None:
        if args.output is None and not args.check:
            print(json.dumps(document, indent=2))
        else:
            print(f"OK: {summary}")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".tmp")
    partial.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, args.output)
    print(f"Wrote {args.output}: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
