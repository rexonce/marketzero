"""Record public bStock supply split across labeled operational addresses."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

BALANCE_OF_SELECTOR = "0x70a08231"
TOTAL_SUPPLY_SELECTOR = "0x18160ddd"
MINT_ENABLED_SELECTOR = "0xd1239730"
BURN_ENABLED_SELECTOR = "0x5dc96d16"
COMPLIANCE_SELECTOR = "0x6290865d"
PAUSE_MANAGER_SELECTOR = "0xabd13afe"
EFFECTIVE_AT_SELECTOR = "0x97a4064f"
IS_TOKEN_PAUSED_SELECTOR = "0x5e76ad54"
ALL_TOKENS_PAUSED_SELECTOR = "0xe1d4cf1f"
BLOCKED_ADDRESSES_SELECTOR = "0x3f0a76c2"
SANCTIONED_ADDRESSES_SELECTOR = "0xa556a563"
DEFAULT_ADMIN_ROLE_SELECTOR = "0xa217fddf"
ISSUER_ROLE_SELECTOR = "0x82aefa24"
GET_ROLE_MEMBERS_SELECTOR = "0xa3246ad3"
RPC_ENDPOINTS = ["https://bsc.publicnode.com", "https://bsc-rpc.publicnode.com", "https://bsc.api.pocket.network"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def rpc_call(session: requests.Session, endpoint: str, method: str, params: list, timeout_secs: float):
    response = session.post(endpoint, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, timeout=timeout_secs)
    response.raise_for_status()
    body = response.json()
    if "error" in body:
        raise ValueError(str(body["error"]))
    return body.get("result")


def rpc_with_fallback(session: requests.Session, method: str, params: list, timeout_secs: float):
    errors = []
    for endpoint in RPC_ENDPOINTS:
        try:
            return rpc_call(session, endpoint, method, params, timeout_secs), endpoint, None
        except Exception as exc:
            errors.append(f"{endpoint}: {exc}")
    return None, None, "; ".join(errors)


def eth_call(session: requests.Session, contract: str, data: str, timeout_secs: float, block_tag: str = "latest"):
    return rpc_with_fallback(session, "eth_call", [{"to": contract, "data": data}, block_tag], timeout_secs)


def uint256_hex_quantity(result: str | None) -> float | None:
    return None if result is None else int(result, 16) / 1e18


def balance_of(session: requests.Session, contract: str, address: str, timeout_secs: float, block_tag: str) -> tuple[float | None, str | None]:
    data = BALANCE_OF_SELECTOR + "0" * 24 + address.lower().removeprefix("0x")
    result, _, error = eth_call(session, contract, data, timeout_secs, block_tag)
    return uint256_hex_quantity(result), error


def bool_hex_quantity(result: str | None) -> bool | None:
    return None if result is None else bool(int(result, 16))


def address_hex_result(result: str | None) -> str | None:
    return None if result is None else "0x" + result[-40:]


def scalar_contract_state(session: requests.Session, contract: str, timeout_secs: float, block_tag: str) -> dict:
    state = {}
    errors = {}
    for key, selector, parser in (
        ("mint_enabled", MINT_ENABLED_SELECTOR, bool_hex_quantity),
        ("burn_enabled", BURN_ENABLED_SELECTOR, bool_hex_quantity),
        ("compliance", COMPLIANCE_SELECTOR, address_hex_result),
        ("pause_manager", PAUSE_MANAGER_SELECTOR, address_hex_result),
        ("multiplier_effective_at", EFFECTIVE_AT_SELECTOR, lambda x: None if x is None else int(x, 16)),
    ):
        result, _, error = eth_call(session, contract, selector, timeout_secs, block_tag)
        state[key] = None if error else parser(result)
        if error:
            errors[key] = error
    return state, errors


def encode_address_word(address: str) -> str:
    return "0" * 24 + address.lower().removeprefix("0x")


def decode_address_array(result: str | None) -> list[str] | None:
    if result is None:
        return None
    try:
        payload = result.removeprefix("0x")
        offset = int(payload[:64], 16) * 2
        count = int(payload[offset : offset + 64], 16)
        start = offset + 64
        return ["0x" + payload[start + i * 64 + 24 : start + (i + 1) * 64] for i in range(count)]
    except (IndexError, TypeError, ValueError):
        return None


def role_members(session: requests.Session, contract: str, timeout_secs: float, block_tag: str) -> tuple[dict, dict]:
    roles = {}
    errors = {}
    for key, selector in (("default_admin", DEFAULT_ADMIN_ROLE_SELECTOR), ("issuer", ISSUER_ROLE_SELECTOR)):
        role_result, _, error = eth_call(session, contract, selector, timeout_secs, block_tag)
        members = None
        if not error and role_result is not None:
            data = GET_ROLE_MEMBERS_SELECTOR + role_result.removeprefix("0x")
            members_result, _, member_error = eth_call(session, contract, data, timeout_secs, block_tag)
            members = decode_address_array(members_result)
            if member_error:
                error = member_error
        roles[key] = members
        if error or members is None:
            errors[f"{key}_role_members"] = error or "could not decode role members"
    return roles, errors


def merge_role_addresses(labeled_addresses: dict[str, str], roles: dict) -> dict[str, str]:
    merged = dict(labeled_addresses)
    known = {address.lower() for address in labeled_addresses.values()}
    for role_name, members in roles.items():
        for index, address in enumerate(members or []):
            if address.lower() not in known:
                base_label = f"{role_name}_role_{index}"
                label = base_label
                suffix = 2
                while label in merged:
                    label = f"{base_label}_{suffix}"
                    suffix += 1
                merged[label] = address
                known.add(address.lower())
    return merged


def control_state(session: requests.Session, contract: str, contract_state: dict, labeled_addresses: dict[str, str], timeout_secs: float, block_tag: str) -> tuple[dict, dict]:
    state = {}
    errors = {}
    pause_manager = contract_state.get("pause_manager")
    compliance = contract_state.get("compliance")
    if pause_manager:
        for key, selector, suffix in (
            ("token_paused", IS_TOKEN_PAUSED_SELECTOR, encode_address_word(contract)),
            ("all_tokens_paused", ALL_TOKENS_PAUSED_SELECTOR, ""),
        ):
            result, _, error = eth_call(session, pause_manager, selector + suffix, timeout_secs, block_tag)
            state[key] = None if error else bool_hex_quantity(result)
            if error:
                errors[key] = error
    if compliance:
        compliance_by_label = {}
        for label, address in labeled_addresses.items():
            entry = {}
            for key, selector, suffix in (
                ("blocked", BLOCKED_ADDRESSES_SELECTOR, encode_address_word(contract) + encode_address_word(address)),
                ("sanctioned", SANCTIONED_ADDRESSES_SELECTOR, encode_address_word(address)),
            ):
                result, _, error = eth_call(session, compliance, selector + suffix, timeout_secs, block_tag)
                entry[key] = None if error else bool_hex_quantity(result)
                if error:
                    errors[f"{label}_{key}"] = error
            compliance_by_label[label] = entry
        state["compliance_by_label"] = compliance_by_label
    return state, errors


def snapshot_supply_breakdown(session: requests.Session, symbol: str, contract: str, labeled_addresses: dict[str, str], timeout_secs: float) -> dict:
    block_result, _, block_error = rpc_with_fallback(session, "eth_blockNumber", [], timeout_secs)
    block_number = None if block_result is None else int(block_result, 16)
    block_tag = None if block_number is None else hex(block_number)
    if block_error or block_tag is None:
        total_supply = None
        total_error = block_error or "missing block number"
        balances = {label: {"address": address.lower(), "raw_balance": None} for label, address in labeled_addresses.items()}
        errors = dict.fromkeys(labeled_addresses, "missing block number")
        roles = {}
        control = {}
        contract_state = {}
    else:
        contract_state = {}
        control = {}
        roles, role_errors = role_members(session, contract, timeout_secs, block_tag)
        effective_addresses = merge_role_addresses(labeled_addresses, roles)
        total_result, _, total_error = eth_call(session, contract, TOTAL_SUPPLY_SELECTOR, timeout_secs, block_tag)
        total_supply = uint256_hex_quantity(total_result)
        balances = {}
        errors = dict(role_errors)
        for label, address in effective_addresses.items():
            value, error = balance_of(session, contract, address, timeout_secs, block_tag)
            balances[label] = {"address": address.lower(), "raw_balance": value}
            if error or value is None:
                errors[label] = error or "missing balance"
        contract_state, state_errors = scalar_contract_state(session, contract, timeout_secs, block_tag)
        errors.update(state_errors)
        control, control_errors = control_state(session, contract, contract_state, effective_addresses, timeout_secs, block_tag)
        errors.update(control_errors)
    tracked = sum(row["raw_balance"] or 0 for row in balances.values())
    critical_missing = total_supply is None or any(row["raw_balance"] is None for row in balances.values())
    other = None if critical_missing else total_supply - tracked
    if other is not None and other < -1e-8:
        errors["unlabeled_balance"] = "negative unlabeled balance at pinned block"
    return {
        "event_type": "bstock_supply_breakdown",
        "research_only": True,
        "captured_utc": utc_now(),
        "captured_ms": int(time.time() * 1000),
        "symbol": symbol,
        "contract": contract.lower(),
        "block_number": block_number,
        "total_supply_raw_units": total_supply,
        "contract_state": contract_state or None,
        "control_state": control or None,
        "role_members": roles or None,
        "labeled_balances": balances,
        "tracked_labeled_raw_units": tracked,
        "unlabeled_raw_units": other,
        "unlabeled_fraction": None if other is None or not total_supply else other / total_supply,
        "errors": errors or None,
        "total_supply_error": total_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--address", action="append", required=True, help="label=0xaddress; repeatable")
    parser.add_argument("--out", required=True)
    parser.add_argument("--timeout-secs", type=float, default=8.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--interval-secs", type=float, default=30.0)
    args = parser.parse_args()
    labeled = {}
    for item in args.address:
        label, address = item.split("=", 1)
        labeled[label] = address
    session = requests.Session()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    while True:
        row = snapshot_supply_breakdown(session, args.symbol, args.contract, labeled, args.timeout_secs)
        with open(out, "a") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        if not args.loop:
            break
        time.sleep(args.interval_secs)


if __name__ == "__main__":
    main()
