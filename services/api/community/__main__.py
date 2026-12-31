"""Provision local accounts without putting passwords in shell history."""

import argparse
from getpass import getpass

from fastapi import HTTPException
from pydantic import ValidationError

from .auth import add_account
from .db import Store, community_root
from .schema import Credentials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    account = sub.add_parser("account")
    account.add_argument("username")
    account.add_argument(
        "--role", choices=("contributor", "reviewer", "adjudicator"), required=True
    )
    account.add_argument(
        "--language", action="append", choices=("lep", "sip"), default=[]
    )
    sub.add_parser("sweep")
    args = parser.parse_args()
    if args.command == "sweep":
        Store(community_root()).sweep()
        return
    languages = sorted(set(args.language))
    if not languages and args.role != "contributor":
        parser.error("Reviewers and adjudicators require at least one --language")
    password = getpass("Password (at least 12 characters): ")
    if password != getpass("Repeat password: "):
        parser.error("Passwords do not match")
    try:
        credentials = Credentials(username=args.username, password=password)
        add_account(Store(community_root()), credentials, args.role, languages)
    except ValidationError as error:
        parser.error(error.errors(include_input=False)[0]["msg"])
    except HTTPException as error:
        parser.error(error.detail)
    print(f"Provisioned {args.role} account {args.username}")


if __name__ == "__main__":
    main()
