"""K14: Pure Cross-Sectional Ranking & Macro Aggregation Kernel (`std.aggregate.cross_section@1`).

Strictly pure, permutation-invariant, zero-ledger-posting kernel computing:
- Subgroup quintiles (`wealth_level` separately per role, e.g. `hh_lf` / `hh_nlf`;
  `scale_level` across firms)
- Ordinal cross-sectional ranks (`profit_rank`, `profit_rate_rank`)
- Exact integer macro aggregates written cleanly to `public_state`:
  * `employment_rate_bp`, `unemployment_rate_bp`, `employed_count`, `labor_force_count`
  * `gdp_proxy`, `real_output_total`, `goods_sales_total`
  * `cpi_proxy`, `inflation_bp`
  * `avg_loan_rate_bp`, `avg_deposit_rate_bp`, `stock_price_index`
  * `total_loans`, `total_deposits`, `total_hh_cash`, `total_firm_cash`, `total_bank_cash`
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from societyir.experiment.random_streams import AddressedRNG
from societyir.kernels.protocol import FrozenView, ResourceEnvelope
from societyir.schema.types import (
    Certificate,
    Fact,
    Intent,
    KernelProperties,
    Mutation,
    Outcome,
    ResolutionPlan,
    StalenessClass,
)

__all__ = ["CrossSectionAggregateKernel"]


def _as_role_set(val: Any, default: Sequence[str] = ()) -> frozenset[str]:
    if isinstance(val, str) and val:
        return frozenset({val})
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return frozenset(str(x) for x in val if x)
    return frozenset(default)


def _int_val(m: Mapping[str, Any], key: str, default: int = 0) -> int:
    v = m.get(key, default)
    if isinstance(v, bool):
        return default
    if isinstance(v, int):
        return v
    return default


class CrossSectionAggregateKernel:
    """K14: Pure cross-sectional quintiles, ranks & macro aggregates (`std.aggregate.cross_section@1`)."""

    KERNEL_ID = "std.aggregate.cross_section@1"

    def properties(self) -> KernelProperties:
        return KernelProperties(
            kernel_id=self.KERNEL_ID,
            input_semantics="multiset",
            deterministic=True,
            permutation_invariant=True,
            partitionable_by=(),
            resource_scope=("agent.rankings", "public.macro"),
            staleness_class=StalenessClass.STRICT_LOGICAL_BATCH,
            complexity="O(N log N)",
            tie_break="metric_then_agent_id",
        )

    def resolve(
        self,
        view: FrozenView,
        intents: tuple[Intent, ...],
        resources: ResourceEnvelope,
        params: dict[str, Any],
        rng: AddressedRNG,
    ) -> ResolutionPlan:
        cash_asset = str(params.get("cash_asset", "cash"))
        lf_roles = _as_role_set(params.get("lf_roles"), ("hh_lf",))
        nlf_roles = _as_role_set(params.get("nlf_roles"), ("hh_nlf",))
        hh_roles = lf_roles | nlf_roles | _as_role_set(params.get("hh_roles"), ())
        firm_roles = _as_role_set(params.get("firm_roles"), ("firm_nec", "firm_lux", "firm"))
        bank_roles = _as_role_set(params.get("bank_roles"), ("bank", "commercial_bank"))
        stock_assets = tuple(str(x) for x in params.get("stock_assets", ("stock_necessity", "stock_luxury")))
        goods_assets = tuple(str(x) for x in params.get("goods_assets", ("goods_necessity", "goods_luxury")))
        cpi_weights_raw = params.get("cpi_weights", {"goods_necessity": 7000, "goods_luxury": 3000})
        cpi_weights = {str(k): max(0, int(v)) for k, v in cpi_weights_raw.items()}
        quintile_bins = max(2, int(params.get("quintile_bins", 5)))
        compute_macro = bool(params.get("compute_macro", True))

        mutations: list[Mutation] = []

        # Helper to compute stock value & net wealth for an agent.
        stock_prices: dict[str, int] = {}
        for sa in stock_assets:
            stock_prices[sa] = max(0, _int_val(view.public_state, f"clearing_price:{sa}", 0))

        goods_prices: dict[str, int] = {}
        for ga in goods_assets:
            goods_prices[ga] = max(0, _int_val(view.public_state, f"avg_price:{ga}", 0))

        def _stock_val(aid: str) -> int:
            return sum(max(0, view.balance_of(aid, sa, 0)) * stock_prices[sa] for sa in stock_assets)

        def _net_wealth(aid: str) -> int:
            attrs = view.agent_attrs.get(aid, {})
            cash = max(0, view.balance_of(aid, cash_asset, 0))
            dep = max(0, _int_val(attrs, "deposit_total", 0))
            debt = max(0, _int_val(attrs, "debt_total", 0))
            return cash + dep + _stock_val(aid) - debt

        def _firm_scale_metric(aid: str) -> int:
            attrs = view.agent_attrs.get(aid, {})
            cash = max(0, view.balance_of(aid, cash_asset, 0))
            inv_val = sum(max(0, view.balance_of(aid, ga, 0)) * max(1, goods_prices.get(ga, 1)) for ga in goods_assets)
            return cash + inv_val + max(0, _int_val(attrs, "last_output", 0)) * 100

        # 1. Household wealth_level quintiles SEPARATELY by role subgroup (LF vs NLF)
        hh_by_role: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for aid in sorted(view.agent_attrs.keys()):
            role = str(view.agent_attrs[aid].get("role", ""))
            if role in hh_roles:
                hh_by_role[role].append((_net_wealth(aid), aid))

        for role in sorted(hh_by_role.keys()):
            rows = sorted(hh_by_role[role])
            n = len(rows)
            for idx, (w_val, aid) in enumerate(rows):
                q = 1 + (idx * quintile_bins) // n
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="wealth_level", value=q))
                mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="net_wealth", value=w_val))

        # 2. Firm scale_level quintiles + profit_rank + profit_rate_rank
        firm_scales: list[tuple[int, str]] = []
        firm_profits: list[tuple[int, str]] = []
        firm_profit_rates: list[tuple[int, str]] = []
        for aid in sorted(view.agent_attrs.keys()):
            attrs = view.agent_attrs[aid]
            if str(attrs.get("role", "")) not in firm_roles:
                continue
            firm_scales.append((_firm_scale_metric(aid), aid))
            firm_profits.append((-_int_val(attrs, "period_profit", 0), aid))
            firm_profit_rates.append((-_int_val(attrs, "profit_rate_bp", 0), aid))

        firm_scales.sort()
        nf = len(firm_scales)
        for idx, (sc_val, aid) in enumerate(firm_scales):
            q = 1 + (idx * quintile_bins) // nf
            mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="scale_level", value=q))
            mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="scale_metric", value=sc_val))

        firm_profits.sort()
        for idx, (_, aid) in enumerate(firm_profits):
            mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="profit_rank", value=idx + 1))

        firm_profit_rates.sort()
        for idx, (_, aid) in enumerate(firm_profit_rates):
            mutations.append(Mutation(op="Patch", target_kind="agent", target_id=aid, field="profit_rate_rank", value=idx + 1))

        macro_summary: dict[str, int] = {}
        if compute_macro:
            lf_total = 0
            lf_employed = 0
            total_hh_cash = 0
            total_firm_cash = 0
            total_bank_cash = 0
            for aid in sorted(view.agent_attrs.keys()):
                attrs = view.agent_attrs[aid]
                role = str(attrs.get("role", ""))
                c = max(0, view.balance_of(aid, cash_asset, 0))
                if role in hh_roles:
                    total_hh_cash += c
                    if role in lf_roles:
                        lf_total += 1
                        if bool(attrs.get("employed", False)):
                            lf_employed += 1
                elif role in firm_roles:
                    total_firm_cash += c
                elif role in bank_roles:
                    total_bank_cash += c

            emp_rate_bp = (lf_employed * 10_000) // max(1, lf_total)
            unemp_rate_bp = 10_000 - emp_rate_bp

            # Contracts totals & weighted average rates
            contracts = view.extra.get("contract", {}) if isinstance(view.extra.get("contract"), Mapping) else {}
            total_loans = 0
            loan_rate_num = 0
            total_deposits = 0
            dep_rate_num = 0
            for cid in sorted(contracts.keys()):
                raw_c = contracts[cid]
                if not isinstance(raw_c, Mapping) or not raw_c.get("active", True):
                    continue
                ck = str(raw_c.get("kind", "")).lower()
                if ck in ("loan", "mortgage"):
                    rp = max(0, _int_val(raw_c, "remaining_principal", _int_val(raw_c, "principal", 0)))
                    rt = max(0, _int_val(raw_c, "rate_bp", 0))
                    total_loans += rp
                    loan_rate_num += rp * rt
                elif ck == "deposit":
                    pr = max(0, _int_val(raw_c, "principal", 0))
                    rt = max(0, _int_val(raw_c, "rate_bp", 0))
                    total_deposits += pr
                    dep_rate_num += pr * rt

            avg_loan_rate_bp = loan_rate_num // total_loans if total_loans > 0 else _int_val(view.public_state, "loan_rate_bp", 0)
            avg_dep_rate_bp = dep_rate_num // total_deposits if total_deposits > 0 else _int_val(view.public_state, "deposit_rate_bp", 0)

            # Real output, goods sales, GDP proxy, CPI & inflation
            real_output_total = 0
            goods_sales_total = 0
            output_value_total = 0
            cpi_num = 0
            cpi_den = 0
            for ga in goods_assets:
                out_q = max(0, _int_val(view.public_state, f"total_output:{ga}", 0))
                turn_g = max(0, _int_val(view.public_state, f"market_turnover:{ga}", 0))
                p_g = max(0, goods_prices.get(ga, 0))
                real_output_total += out_q
                goods_sales_total += turn_g
                output_value_total += out_q * p_g
                w = cpi_weights.get(ga, 0)
                if p_g > 0 and w > 0:
                    cpi_num += p_g * w
                    cpi_den += w

            total_rnd = max(0, _int_val(view.public_state, "total_rnd_spend", 0))
            gdp_proxy = goods_sales_total + total_rnd + max(0, output_value_total - goods_sales_total) // 4
            cpi_proxy = cpi_num // cpi_den if cpi_den > 0 else _int_val(view.public_state, "cpi_proxy", 0)
            prev_cpi = _int_val(view.public_state, "cpi_proxy", cpi_proxy)
            inflation_bp = ((cpi_proxy - prev_cpi) * 10_000) // prev_cpi if prev_cpi > 0 else 0

            valid_stock_prices = [stock_prices[sa] for sa in stock_assets if stock_prices[sa] > 0]
            stock_price_index = sum(valid_stock_prices) // len(valid_stock_prices) if valid_stock_prices else 0
            total_stock_volume = sum(max(0, _int_val(view.public_state, f"clearing_volume:{sa}", 0)) for sa in stock_assets)

            macro_summary = {
                "employment_rate_bp": emp_rate_bp,
                "unemployment_rate_bp": unemp_rate_bp,
                "employed_count": lf_employed,
                "labor_force_count": lf_total,
                "gdp_proxy": gdp_proxy,
                "real_output_total": real_output_total,
                "goods_sales_total": goods_sales_total,
                "cpi_proxy": cpi_proxy,
                "inflation_bp": inflation_bp,
                "avg_loan_rate_bp": avg_loan_rate_bp,
                "avg_deposit_rate_bp": avg_dep_rate_bp,
                "total_loans": total_loans,
                "total_deposits": total_deposits,
                "total_hh_cash": total_hh_cash,
                "total_firm_cash": total_firm_cash,
                "total_bank_cash": total_bank_cash,
                "stock_price_index": stock_price_index,
                "total_stock_volume": total_stock_volume,
            }
            for k in sorted(macro_summary.keys()):
                mutations.append(
                    Mutation(
                        op="Patch",
                        target_kind="public",
                        target_id="macro",
                        field=k,
                        value=macro_summary[k],
                    )
                )

        outcomes = tuple(
            Outcome(
                intent_id=it.intent_id,
                agent_id=it.agent_id,
                status="AGGREGATED",
                filled_qty=1,
                details={},
            )
            for it in sorted(intents, key=lambda x: x.intent_id)
        )
        cert = Certificate(
            kernel_id=self.KERNEL_ID,
            valid=(len(outcomes) == len(intents)),
            summary={
                "firms_ranked": nf,
                "hh_groups": {r: len(v) for r, v in sorted(hh_by_role.items())},
                "macro": macro_summary,
            },
            checks=("zero_ledger_drift", "every_intent_has_outcome"),
        )
        facts = (
            Fact(
                fact_id=f"k14:{view.tick}:cross_section",
                schema="cross_section.aggregated",
                payload={"firms_ranked": nf, **macro_summary},
                logical_time=(view.tick, 0, 0),
            ),
        )
        return ResolutionPlan(
            outcomes=outcomes,
            mutations=tuple(mutations),
            postings=(),
            events=(),
            facts=facts,
            certificate=cert,
        )
