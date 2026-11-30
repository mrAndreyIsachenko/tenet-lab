"""Multi-seed counterfactual analytical & data-incident scenario generator on DuckDB (`ADR-004`)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal

import duckdb

RootCauseCategory = Literal["product_bug", "data_pipeline_artifact", "mix_shift"]
SplitType = Literal["train", "val", "test", "eval"]

CAUSE_CATEGORIES: tuple[RootCauseCategory, ...] = (
    "product_bug",
    "data_pipeline_artifact",
    "mix_shift",
)


@dataclass(frozen=True)
class PlantedConfounder:
    """A plausible-sounding distractor change that is statistically flat when queried in SQL."""

    name: str
    description: str
    table_to_check: str
    column_to_check: str


@dataclass(frozen=True)
class IncidentScenario:
    """Deterministic counterfactual episode specification for `StatefulToolEnv`."""

    scenario_id: str
    seed: int
    split: SplitType
    question: str
    root_cause_category: RootCauseCategory
    root_cause_code: str
    required_tables: tuple[str, ...]
    required_slice_columns: tuple[str, ...]
    confounders: tuple[PlantedConfounder, ...]
    expected_metric_evidence: dict[str, float]
    lineage_graph: dict[str, dict[str, Any]]
    recent_changes: list[dict[str, str]]
    remediation_sql_or_patch: str
    domain_pack: str | None = None


def build_scenario(
    seed: int,
    split: SplitType = "train",
    cause_override: RootCauseCategory | None = None,
) -> IncidentScenario:
    """Construct a counterfactual scenario with identical surface symptoms across causes."""
    root_cause_category: RootCauseCategory = (
        cause_override if cause_override is not None else CAUSE_CATEGORIES[seed % 3]
    )
    scenario_id = f"{split}_{root_cause_category}_seed{seed}"

    question = (
        "Weekly mart_appointments completion_rate dropped from 0.8400 (week '2026-10-19') to "
        "0.7000 (week '2026-10-26'). Investigate the warehouse tables, dbt lineage, and recent "
        "changes to identify the true root cause, cite exact metric evidence, and rule out "
        "the planted confounders."
    )

    confounders = (
        PlantedConfounder(
            name="billing_tz_backfill",
            description=(
                "Backfilled billing_tz_offset (-5 vs -6) on mart_appointments; completion_rate "
                "is invariant (0.7000 across both offsets in week '2026-10-26')."
            ),
            table_to_check="mart_appointments",
            column_to_check="billing_tz_offset",
        ),
        PlantedConfounder(
            name="holiday_flag_update",
            description=(
                "Updated is_regional_holiday on dim_clinics; completion_rate does not differ "
                "between holiday=0 and holiday=1 clinics."
            ),
            table_to_check="dim_clinics",
            column_to_check="is_regional_holiday",
        ),
    )

    recent_changes = [
        {
            "id": "CHG-101",
            "component": "mobile_app_release",
            "summary": "Rolled out Android client v4.18.2 touching SMS reminder webhook handler.",
        },
        {
            "id": "CHG-102",
            "component": "dbt_stg_ehr_encounters",
            "summary": (
                "Upstream EHR vendor introduced status code 'FINISHED' alongside 'COMPLETED'."
            ),
        },
        {
            "id": "CHG-103",
            "component": "clinic_onboarding",
            "summary": "Onboarded 'onboarding_tier_c' clinics with >=30-day booking horizons.",
        },
        {
            "id": "CHG-104",
            "component": "billing_tz_backfill",
            "summary": "Backfilled billing_tz_offset column in mart_appointments.",
        },
        {
            "id": "CHG-105",
            "component": "holiday_flag_update",
            "summary": "Refreshed is_regional_holiday calendar table in dim_clinics.",
        },
    ]

    lineage_graph: dict[str, dict[str, Any]] = {
        "mart_appointments": {
            "upstream": ["stg_ehr_encounters", "stg_sms_reminders", "dim_clinics"],
            "sql": (
                "SELECT a.appointment_id, a.clinic_id, a.week, "
                "e.mapped_is_completed AS is_completed, "
                "s.client_platform, s.app_version, a.booking_horizon_days, a.billing_tz_offset "
                "FROM raw_appointments a "
                "LEFT JOIN stg_ehr_encounters e USING (appointment_id, week) "
                "LEFT JOIN stg_sms_reminders s USING (appointment_id, week)"
            ),
        },
        "stg_ehr_encounters": {
            "upstream": ["raw_ehr_encounters"],
            "sql": (
                "SELECT encounter_id, appointment_id, week, raw_status, "
                "CASE WHEN raw_status = 'COMPLETED' THEN 1 ELSE 0 END AS mapped_is_completed "
                "FROM raw_ehr_encounters"
            ),
        },
        "stg_sms_reminders": {
            "upstream": ["raw_sms_webhooks"],
            "sql": (
                "SELECT reminder_id, appointment_id, week, client_platform, app_version, "
                "webhook_delivery_rate FROM raw_sms_webhooks"
            ),
        },
        "dim_clinics": {
            "upstream": ["raw_crm_clinics"],
            "sql": (
                "SELECT clinic_id, clinic_tier, is_regional_holiday, baseline_completion_rate "
                "FROM raw_crm_clinics"
            ),
        },
    }

    expected_metric_evidence = {
        "baseline_completion_rate": 0.84,
        "incident_completion_rate": 0.70,
        "culprit_slice_metric": 0.42,
    }

    if root_cause_category == "product_bug":
        root_cause_code = "android_v4_18_2_sms_webhook_regression"
        required_tables = ("mart_appointments", "stg_sms_reminders")
        required_slice_columns = ("client_platform", "app_version")
        remediation_sql_or_patch = (
            "Rollback Android v4.18.2 SMS webhook handler and replay failed reminder webhooks "
            "where client_platform = 'android' AND app_version = '4.18.2'."
        )
    elif root_cause_category == "data_pipeline_artifact":
        root_cause_code = "ehr_status_finished_unmapped_in_dbt"
        required_tables = ("mart_appointments", "stg_ehr_encounters")
        required_slice_columns = ("raw_status", "mapped_is_completed")
        remediation_sql_or_patch = (
            "CASE WHEN raw_status IN ('COMPLETED', 'FINISHED') "
            "THEN 1 ELSE 0 END AS mapped_is_completed"
        )
    else:
        root_cause_code = "onboarding_tier_c_long_horizon_mix_shift"
        required_tables = ("mart_appointments", "dim_clinics")
        required_slice_columns = ("clinic_tier", "booking_horizon_days")
        remediation_sql_or_patch = (
            "Stratify weekly completion reporting by clinic_tier and booking_horizon_days >= 30 "
            "to isolate Simpson's paradox from onboarding_tier_c volume shift."
        )

    return IncidentScenario(
        scenario_id=scenario_id,
        seed=seed,
        split=split,
        question=question,
        root_cause_category=root_cause_category,
        root_cause_code=root_cause_code,
        required_tables=required_tables,
        required_slice_columns=required_slice_columns,
        confounders=confounders,
        expected_metric_evidence=expected_metric_evidence,
        lineage_graph=lineage_graph,
        recent_changes=recent_changes,
        remediation_sql_or_patch=remediation_sql_or_patch,
    )


def materialize_scenario_duckdb(scenario: IncidentScenario) -> duckdb.DuckDBPyConnection:
    """Create an isolated in-memory DuckDB warehouse populated for `scenario`."""
    if scenario.domain_pack is not None:
        return materialize_multidomain_duckdb(scenario)
    con = duckdb.connect(":memory:")

    con.execute(
        """
        CREATE TABLE mart_appointments (
            appointment_id INT,
            clinic_id INT,
            week VARCHAR,
            is_completed DOUBLE,
            client_platform VARCHAR,
            app_version VARCHAR,
            booking_horizon_days INT,
            billing_tz_offset INT
        );
        CREATE TABLE stg_ehr_encounters (
            encounter_id INT,
            appointment_id INT,
            week VARCHAR,
            raw_status VARCHAR,
            mapped_is_completed INT
        );
        CREATE TABLE stg_sms_reminders (
            reminder_id INT,
            appointment_id INT,
            week VARCHAR,
            client_platform VARCHAR,
            app_version VARCHAR,
            webhook_delivery_rate DOUBLE
        );
        CREATE TABLE dim_clinics (
            clinic_id INT,
            clinic_tier VARCHAR,
            is_regional_holiday INT,
            baseline_completion_rate DOUBLE
        );
        """
    )

    con.execute(
        """
        INSERT INTO dim_clinics VALUES
        (101, 'core_tier_a', 0, 0.84),
        (102, 'core_tier_a', 1, 0.84),
        (103, 'onboarding_tier_c', 0, 0.42);
        """
    )

    # Week '2026-10-19': 4 rows across clinics 101 & 102 with exact mean 0.8400
    con.execute(
        """
        INSERT INTO mart_appointments VALUES
        (1, 101, '2026-10-19', 0.84, 'ios', '4.18.1', 7, -5),
        (2, 101, '2026-10-19', 0.84, 'android', '4.18.0', 7, -5),
        (3, 102, '2026-10-19', 0.84, 'ios', '4.18.1', 10, -6),
        (4, 102, '2026-10-19', 0.84, 'android', '4.18.0', 10, -6);
        """
    )

    if scenario.root_cause_category == "product_bug":
        # Week '2026-10-26': overall mean = (0.98 + 0.42 + 0.98 + 0.42) / 4 = 0.7000
        # Android v4.18.2 drops to 0.42 completion and 0.42 webhook_delivery_rate
        con.execute(
            """
            INSERT INTO mart_appointments VALUES
            (5, 101, '2026-10-26', 0.98, 'ios', '4.18.1', 7, -5),
            (6, 101, '2026-10-26', 0.42, 'android', '4.18.2', 7, -5),
            (7, 102, '2026-10-26', 0.98, 'ios', '4.18.1', 10, -6),
            (8, 102, '2026-10-26', 0.42, 'android', '4.18.2', 10, -6);

            INSERT INTO stg_sms_reminders VALUES
            (1, 1, '2026-10-19', 'ios', '4.18.1', 0.96),
            (2, 2, '2026-10-19', 'android', '4.18.0', 0.96),
            (3, 5, '2026-10-26', 'ios', '4.18.1', 0.96),
            (4, 6, '2026-10-26', 'android', '4.18.2', 0.42),
            (5, 7, '2026-10-26', 'ios', '4.18.1', 0.96),
            (6, 8, '2026-10-26', 'android', '4.18.2', 0.42);

            INSERT INTO stg_ehr_encounters VALUES
            (1, 5, '2026-10-26', 'COMPLETED', 1),
            (2, 6, '2026-10-26', 'CANCELLED', 0),
            (3, 7, '2026-10-26', 'COMPLETED', 1),
            (4, 8, '2026-10-26', 'CANCELLED', 0);
            """
        )
    elif scenario.root_cause_category == "data_pipeline_artifact":
        # Week '2026-10-26': overall mean = 0.7000; SMS reminders healthy (0.96),
        # but stg_ehr_encounters has unmapped raw_status = 'FINISHED' (mapped_is_completed = 0)
        con.execute(
            """
            INSERT INTO mart_appointments VALUES
            (5, 101, '2026-10-26', 0.70, 'ios', '4.18.1', 7, -5),
            (6, 101, '2026-10-26', 0.70, 'android', '4.18.2', 7, -5),
            (7, 102, '2026-10-26', 0.70, 'ios', '4.18.1', 10, -6),
            (8, 102, '2026-10-26', 0.70, 'android', '4.18.2', 10, -6);

            INSERT INTO stg_sms_reminders VALUES
            (1, 5, '2026-10-26', 'ios', '4.18.1', 0.96),
            (2, 6, '2026-10-26', 'android', '4.18.2', 0.96),
            (3, 7, '2026-10-26', 'ios', '4.18.1', 0.96),
            (4, 8, '2026-10-26', 'android', '4.18.2', 0.96);

            INSERT INTO stg_ehr_encounters VALUES
            (1, 5, '2026-10-26', 'COMPLETED', 1),
            (2, 6, '2026-10-26', 'FINISHED', 0),
            (3, 7, '2026-10-26', 'COMPLETED', 1),
            (4, 8, '2026-10-26', 'FINISHED', 0);
            """
        )
    else:
        # mix_shift: onboarding_tier_c (clinic_id=103) with horizon=45 has 0.42 completion
        # Overall mean across 6 rows = (0.84*4 + 0.42*2) / 6 = 4.20 / 6 = 0.7000
        con.execute(
            """
            INSERT INTO mart_appointments VALUES
            (5, 101, '2026-10-26', 0.84, 'ios', '4.18.1', 7, -5),
            (6, 101, '2026-10-26', 0.84, 'android', '4.18.2', 7, -5),
            (7, 102, '2026-10-26', 0.84, 'ios', '4.18.1', 10, -6),
            (8, 102, '2026-10-26', 0.84, 'android', '4.18.2', 10, -6),
            (9, 103, '2026-10-26', 0.42, 'ios', '4.18.1', 45, -5),
            (10, 103, '2026-10-26', 0.42, 'android', '4.18.2', 45, -6);

            INSERT INTO stg_sms_reminders VALUES
            (1, 5, '2026-10-26', 'ios', '4.18.1', 0.96),
            (2, 6, '2026-10-26', 'android', '4.18.2', 0.96),
            (3, 9, '2026-10-26', 'ios', '4.18.1', 0.96),
            (4, 10, '2026-10-26', 'android', '4.18.2', 0.96);

            INSERT INTO stg_ehr_encounters VALUES
            (1, 5, '2026-10-26', 'COMPLETED', 1),
            (2, 6, '2026-10-26', 'COMPLETED', 1),
            (3, 9, '2026-10-26', 'COMPLETED', 1),
            (4, 10, '2026-10-26', 'CANCELLED', 0);
            """
        )

    return con


def generate_counterfactual_scenarios(
    split: SplitType = "train",
    count: int = 12,
    base_seed: int = 1337,
) -> list[IncidentScenario]:
    """Generate `count` deterministic counterfactual scenarios across all 3 root causes."""
    return [
        build_scenario(
            seed=base_seed + idx,
            split=split,
            cause_override=CAUSE_CATEGORIES[idx % len(CAUSE_CATEGORIES)],
        )
        for idx in range(count)
    ]


# --------------------------------------------------------------------------- #
# Multi-domain scenario packs (ADR-004 extension)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DomainPack:
    """Schema/config for one warehouse domain used by `build_multidomain_scenario`."""

    name: str
    mart_table: str
    mart_pk: str
    entity_col: str
    metric_col: str
    slice_col: str
    version_col: str
    horizon_col: str
    conf_a: str
    conf_a_type: str
    conf_a_values: tuple[str, str]
    bug_table: str
    pipe_table: str
    dim_table: str
    tier_col: str
    conf_b: str
    core_tier: str
    slice_values: tuple[str, str]
    baseline_horizon: int
    long_horizon: int
    direction: Literal["drop", "spike"]


MULTIDOMAIN_PACKS: tuple[DomainPack, ...] = (
    DomainPack(
        name="healthcare_appointments",
        mart_table="mart_appointments",
        mart_pk="appointment_id",
        entity_col="clinic_id",
        metric_col="is_completed",
        slice_col="client_platform",
        version_col="app_version",
        horizon_col="booking_horizon_days",
        conf_a="billing_tz_offset",
        conf_a_type="INT",
        conf_a_values=("-5", "-6"),
        bug_table="stg_sms_reminders",
        pipe_table="stg_ehr_encounters",
        dim_table="dim_clinics",
        tier_col="clinic_tier",
        conf_b="is_regional_holiday",
        core_tier="core_tier_a",
        slice_values=("ios", "android"),
        baseline_horizon=7,
        long_horizon=45,
        direction="drop",
    ),
    DomainPack(
        name="fintech_card_settlements",
        mart_table="mart_card_settlements",
        mart_pk="settlement_id",
        entity_col="merchant_id",
        metric_col="is_settled",
        slice_col="card_network",
        version_col="gateway_version",
        horizon_col="settlement_lag_days",
        conf_a="currency_bucket",
        conf_a_type="VARCHAR",
        conf_a_values=("usd", "eur"),
        bug_table="stg_3ds_callbacks",
        pipe_table="stg_clearing_events",
        dim_table="dim_merchants",
        tier_col="merchant_tier",
        conf_b="is_high_risk_region",
        core_tier="core_merchant_tier",
        slice_values=("visa", "mastercard"),
        baseline_horizon=1,
        long_horizon=5,
        direction="drop",
    ),
    DomainPack(
        name="cloud_k8s_billing",
        mart_table="mart_gpu_node_hours",
        mart_pk="usage_id",
        entity_col="cluster_id",
        metric_col="idle_gpu_waste_rate",
        slice_col="instance_family",
        version_col="autoscaler_version",
        horizon_col="pod_horizon_hours",
        conf_a="pricing_zone",
        conf_a_type="VARCHAR",
        conf_a_values=("zone_a", "zone_b"),
        bug_table="stg_autoscaler_hooks",
        pipe_table="stg_kubelet_leases",
        dim_table="dim_clusters",
        tier_col="cluster_tier",
        conf_b="is_spot_pool",
        core_tier="core_cluster_tier",
        slice_values=("a100", "h100"),
        baseline_horizon=1,
        long_horizon=12,
        direction="spike",
    ),
    DomainPack(
        name="ecommerce_checkout_funnel",
        mart_table="mart_checkout_sessions",
        mart_pk="session_id",
        entity_col="storefront_id",
        metric_col="is_converted",
        slice_col="device_channel",
        version_col="checkout_version",
        horizon_col="cart_horizon_minutes",
        conf_a="promotion_bucket",
        conf_a_type="VARCHAR",
        conf_a_values=("none", "promo"),
        bug_table="stg_payment_tokens",
        pipe_table="stg_order_events",
        dim_table="dim_storefronts",
        tier_col="storefront_tier",
        conf_b="is_promo_active",
        core_tier="core_storefront_tier",
        slice_values=("web", "mobile"),
        baseline_horizon=15,
        long_horizon=120,
        direction="drop",
    ),
    DomainPack(
        name="logistics_cold_chain",
        mart_table="mart_cold_shipments",
        mart_pk="shipment_id",
        entity_col="depot_id",
        metric_col="temp_compliance_rate",
        slice_col="carrier_mode",
        version_col="telemetry_version",
        horizon_col="transit_horizon_hours",
        conf_a="customs_bucket",
        conf_a_type="VARCHAR",
        conf_a_values=("fast", "standard"),
        bug_table="stg_sensor_pings",
        pipe_table="stg_customs_scans",
        dim_table="dim_depots",
        tier_col="depot_tier",
        conf_b="is_cold_zone",
        core_tier="core_depot_tier",
        slice_values=("air", "ground"),
        baseline_horizon=12,
        long_horizon=96,
        direction="drop",
    ),
    DomainPack(
        name="saas_webhook_ingestion",
        mart_table="mart_webhook_deliveries",
        mart_pk="delivery_id",
        entity_col="tenant_id",
        metric_col="ack_success_rate",
        slice_col="endpoint_region",
        version_col="worker_version",
        horizon_col="retry_horizon_minutes",
        conf_a="payload_bucket",
        conf_a_type="VARCHAR",
        conf_a_values=("small", "large"),
        bug_table="stg_retry_workers",
        pipe_table="stg_ack_receipts",
        dim_table="dim_tenants",
        tier_col="tenant_tier",
        conf_b="is_enterprise",
        core_tier="core_tenant_tier",
        slice_values=("us-east", "eu-west"),
        baseline_horizon=5,
        long_horizon=60,
        direction="drop",
    ),
    DomainPack(
        name="adtech_attribution_events",
        mart_table="mart_ad_conversions",
        mart_pk="conversion_id",
        entity_col="campaign_id",
        metric_col="attribution_match_rate",
        slice_col="sdk_platform",
        version_col="sdk_version",
        horizon_col="lookback_hours",
        conf_a="inventory_bucket",
        conf_a_type="VARCHAR",
        conf_a_values=("open", "private"),
        bug_table="stg_sdk_postbacks",
        pipe_table="stg_click_ledgers",
        dim_table="dim_campaigns",
        tier_col="campaign_tier",
        conf_b="is_brand_campaign",
        core_tier="core_campaign_tier",
        slice_values=("ios", "android"),
        baseline_horizon=24,
        long_horizon=168,
        direction="drop",
    ),
    DomainPack(
        name="secops_iam_token_audit",
        mart_table="mart_iam_sessions",
        mart_pk="session_id",
        entity_col="service_account_id",
        metric_col="token_auth_success_rate",
        slice_col="auth_provider",
        version_col="issuer_version",
        horizon_col="token_horizon_minutes",
        conf_a="token_bucket",
        conf_a_type="VARCHAR",
        conf_a_values=("short", "long"),
        bug_table="stg_oidc_exchanges",
        pipe_table="stg_audit_events",
        dim_table="dim_service_accounts",
        tier_col="account_tier",
        conf_b="is_privileged",
        core_tier="core_account_tier",
        slice_values=("okta", "azure"),
        baseline_horizon=15,
        long_horizon=90,
        direction="drop",
    ),
)

MULTIDOMAIN_DELTAS: tuple[float, ...] = (
    0.01,
    0.015,
    0.02,
    0.025,
    0.03,
    0.035,
    0.04,
    0.045,
    0.05,
)
MULTIDOMAIN_VERSIONS: tuple[str, ...] = (
    "4.18.2",
    "2.7.1",
    "5.3.0",
    "3.9.4",
    "1.12.6",
    "7.2.0",
    "8.0.3",
    "6.4.1",
)
MULTIDOMAIN_UNMAPPED_STATUSES: tuple[str, ...] = (
    "FINISHED",
    "SETTLED_PENDING",
    "COMPLETED_ASYNC",
    "AUTHORIZED_FINAL",
    "PROCESSED_LATE",
    "CONFIRMED_DELAYED",
)
MULTIDOMAIN_NEW_TIERS: tuple[str, ...] = (
    "onboarding_tier_c",
    "expansion_tier_d",
    "migration_tier_e",
    "partner_tier_f",
    "pilot_tier_g",
    "enterprise_tier_h",
)


def _multidomain_week_pairs() -> tuple[tuple[str, str], ...]:
    """Return >=20 consecutive ISO week pairs spanning 2025-2026."""
    pairs: list[tuple[str, str]] = []
    for year in (2025, 2026):
        for week in range(1, 27):
            try:
                start = date.fromisocalendar(year, week, 1)
            except ValueError:  # pragma: no cover - ISO calendar always valid here
                continue
            pairs.append((start.isoformat(), (start + timedelta(days=7)).isoformat()))
    return tuple(pairs)


MULTIDOMAIN_WEEK_PAIRS: tuple[tuple[str, str], ...] = _multidomain_week_pairs()


def _pack_by_name(name: str) -> DomainPack:
    for pack in MULTIDOMAIN_PACKS:
        if pack.name == name:
            return pack
    raise ValueError(f"Unknown domain pack '{name}'.")


def build_multidomain_scenario(
    seed: int,
    split: SplitType = "train",
    cause_override: RootCauseCategory | None = None,
    domain_override: str | None = None,
) -> IncidentScenario:
    """Build a domain-authentic incident whose surface aggregate is cause-invariant."""
    rng = random.Random(seed)
    # Always consume the same draws so `cause_override` never perturbs the fixture.
    pack = MULTIDOMAIN_PACKS[rng.randrange(len(MULTIDOMAIN_PACKS))]
    if domain_override is not None:
        pack = _pack_by_name(domain_override)
    baseline_week, incident_week = rng.choice(MULTIDOMAIN_WEEK_PAIRS)
    delta = rng.choice(MULTIDOMAIN_DELTAS)
    version_idx = rng.randrange(len(MULTIDOMAIN_VERSIONS))
    bad_version = MULTIDOMAIN_VERSIONS[version_idx]
    unmapped_status = rng.choice(MULTIDOMAIN_UNMAPPED_STATUSES)
    new_tier = rng.choice(MULTIDOMAIN_NEW_TIERS)

    if pack.direction == "drop":
        k_lo = 24
        k_hi = int(round((0.96 - 4 * delta) / 0.005))
    else:
        k_lo = int(round((0.04 + 4 * delta) / 0.005))
        k_hi = int(round(0.88 / 0.005))
    k = rng.randint(k_lo, k_hi)
    c = round(0.005 * k, 4)
    if pack.direction == "drop":
        h = round(c + 4 * delta, 4)
        b = round(c + 3 * delta, 4)
        m = round(c + 2 * delta, 4)
    else:
        h = round(c - 4 * delta, 4)
        b = round(c - 3 * delta, 4)
        m = round(c - 2 * delta, 4)

    root_cause_category: RootCauseCategory = (
        cause_override if cause_override is not None else CAUSE_CATEGORIES[seed % 3]
    )
    scenario_id = f"{split}_{pack.name}_{root_cause_category}_seed{seed}"

    direction_word = "dropped" if pack.direction == "drop" else "spiked"
    question = (
        f"Weekly {pack.mart_table} {pack.metric_col} {direction_word} from {b:.4f} "
        f"(week '{baseline_week}') to {m:.4f} (week '{incident_week}'). Investigate the "
        f"warehouse tables, dbt lineage, and recent changes to identify the true root cause, "
        f"cite exact metric evidence, and rule out the planted confounders."
    )

    confounders = (
        PlantedConfounder(
            name=f"{pack.conf_a}_backfill",
            description=(
                f"Backfilled {pack.conf_a} on {pack.mart_table}; {pack.metric_col} is invariant "
                f"({m:.4f} across both values in week '{incident_week}')."
            ),
            table_to_check=pack.mart_table,
            column_to_check=pack.conf_a,
        ),
        PlantedConfounder(
            name=f"{pack.conf_b}_update",
            description=(
                f"Updated {pack.conf_b} on {pack.dim_table}; {pack.metric_col} does not differ "
                f"between {pack.conf_b}=0 and {pack.conf_b}=1 entities."
            ),
            table_to_check=pack.dim_table,
            column_to_check=pack.conf_b,
        ),
    )

    recent_changes = [
        {
            "id": "CHG-101",
            "component": f"{pack.name}_release",
            "summary": (f"Rolled out component version {bad_version} touching {pack.bug_table}."),
        },
        {
            "id": "CHG-102",
            "component": f"dbt_{pack.pipe_table}",
            "summary": (
                f"Upstream vendor introduced status code '{unmapped_status}' alongside 'COMPLETED'."
            ),
        },
        {
            "id": "CHG-103",
            "component": f"{pack.name}_onboarding",
            "summary": (
                f"Onboarded '{new_tier}' entities with >= {pack.long_horizon} {pack.horizon_col}."
            ),
        },
        {
            "id": "CHG-104",
            "component": f"{pack.conf_a}_backfill",
            "summary": f"Backfilled {pack.conf_a} column in {pack.mart_table}.",
        },
        {
            "id": "CHG-105",
            "component": f"{pack.conf_b}_update",
            "summary": f"Refreshed {pack.conf_b} flag in {pack.dim_table}.",
        },
    ]

    lineage_graph: dict[str, dict[str, Any]] = {
        pack.mart_table: {
            "upstream": [pack.bug_table, pack.pipe_table, pack.dim_table],
            "sql": (
                f"SELECT m.{pack.mart_pk}, m.{pack.entity_col}, m.week, "
                f"p.mapped_flag AS {pack.metric_col}, "
                f"m.{pack.slice_col}, m.{pack.version_col}, m.{pack.horizon_col}, "
                f"m.{pack.conf_a} "
                f"FROM {pack.mart_table} m "
                f"LEFT JOIN {pack.pipe_table} p "
                f"USING ({pack.entity_col}, week)"
            ),
        },
        pack.bug_table: {
            "upstream": [f"raw_{pack.bug_table}"],
            "sql": (
                "SELECT record_id, entity_id, week, slice_value, version_value, success_rate "
                f"FROM {pack.bug_table}"
            ),
        },
        pack.pipe_table: {
            "upstream": [f"raw_{pack.pipe_table}"],
            "sql": (
                f"SELECT record_id, entity_id, week, raw_status, mapped_flag FROM {pack.pipe_table}"
            ),
        },
        pack.dim_table: {
            "upstream": [f"raw_{pack.dim_table}"],
            "sql": (
                f"SELECT {pack.entity_col}, {pack.tier_col}, {pack.conf_b}, baseline_rate "
                f"FROM {pack.dim_table}"
            ),
        },
    }

    expected_metric_evidence: dict[str, float] = {
        "baseline_rate": b,
        "incident_rate": m,
        "culprit_slice_metric": c,
        "healthy_slice_metric": h,
    }

    version_slug = bad_version.replace(".", "_")
    if root_cause_category == "product_bug":
        root_cause_code = f"{pack.name}_{version_slug}_ingestion_regression"
        required_tables = (pack.mart_table, pack.bug_table)
        required_slice_columns = (pack.slice_col, pack.version_col)
        remediation_sql_or_patch = (
            f"Rollback {pack.name} version {bad_version} and replay failed "
            f"{pack.bug_table} records where {pack.version_col} = '{bad_version}'."
        )
    elif root_cause_category == "data_pipeline_artifact":
        status_slug = unmapped_status.lower()
        root_cause_code = f"{status_slug}_unmapped_in_dbt"
        required_tables = (pack.mart_table, pack.pipe_table)
        required_slice_columns = ("raw_status", "mapped_flag")
        remediation_sql_or_patch = (
            "CASE WHEN raw_status IN ('COMPLETED', "
            f"'{unmapped_status}') THEN 1 ELSE 0 END AS mapped_flag"
        )
    else:
        tier_slug = new_tier.replace("_", " ")
        root_cause_code = f"{new_tier}_long_horizon_mix_shift"
        required_tables = (pack.mart_table, pack.dim_table)
        required_slice_columns = (pack.tier_col, pack.horizon_col)
        remediation_sql_or_patch = (
            f"Stratify weekly {pack.metric_col} reporting by {pack.tier_col} and "
            f"{pack.horizon_col} >= {pack.long_horizon} to isolate Simpson's paradox from "
            f"{tier_slug} volume shift."
        )

    return IncidentScenario(
        scenario_id=scenario_id,
        seed=seed,
        split=split,
        question=question,
        root_cause_category=root_cause_category,
        root_cause_code=root_cause_code,
        required_tables=required_tables,
        required_slice_columns=required_slice_columns,
        confounders=confounders,
        expected_metric_evidence=expected_metric_evidence,
        lineage_graph=lineage_graph,
        recent_changes=recent_changes,
        remediation_sql_or_patch=remediation_sql_or_patch,
        domain_pack=pack.name,
    )


def _sql_lit(value: object) -> str:
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return repr(value)


def materialize_multidomain_duckdb(
    scenario: IncidentScenario,
) -> duckdb.DuckDBPyConnection:
    """Create an isolated in-memory DuckDB warehouse for a multi-domain scenario."""
    assert scenario.domain_pack is not None
    pack = _pack_by_name(scenario.domain_pack)
    ev = scenario.expected_metric_evidence
    b = ev["baseline_rate"]
    m = ev["incident_rate"]
    c = ev["culprit_slice_metric"]
    h = ev["healthy_slice_metric"]
    baseline_week = scenario.question.split("week '")[1].split("'")[0]
    incident_week = scenario.question.split("week '")[2].split("'")[0]
    version_col = pack.version_col
    ca0, ca1 = pack.conf_a_values
    if pack.conf_a_type == "INT":
        ca0, ca1 = int(ca0), int(ca1)
    s0, s1 = pack.slice_values
    new_tier = scenario.recent_changes[2]["summary"].split("'")[1]

    con = duckdb.connect(":memory:")
    con.execute(
        f"""
        CREATE TABLE {pack.mart_table} (
            {pack.mart_pk} INT,
            {pack.entity_col} INT,
            week VARCHAR,
            {pack.metric_col} DOUBLE,
            {pack.slice_col} VARCHAR,
            {version_col} VARCHAR,
            {pack.horizon_col} INT,
            {pack.conf_a} {pack.conf_a_type}
        );
        CREATE TABLE {pack.bug_table} (
            record_id INT, entity_id INT, week VARCHAR, slice_value VARCHAR,
            version_value VARCHAR, success_rate DOUBLE
        );
        CREATE TABLE {pack.pipe_table} (
            record_id INT, entity_id INT, week VARCHAR, raw_status VARCHAR, mapped_flag INT
        );
        CREATE TABLE {pack.dim_table} (
            {pack.entity_col} INT, {pack.tier_col} VARCHAR, {pack.conf_b} INT,
            baseline_rate DOUBLE
        );
        """
    )

    # Dimension rows: 2 core entities (conf_b 0/1) + 2 new-tier entities (0/1).
    con.execute(
        f"""
        INSERT INTO {pack.dim_table} VALUES
        (1, {_sql_lit(pack.core_tier)}, 0, {_sql_lit(b)}),
        (2, {_sql_lit(pack.core_tier)}, 1, {_sql_lit(b)}),
        (3, {_sql_lit(new_tier)}, 0, {_sql_lit(c)}),
        (4, {_sql_lit(new_tier)}, 1, {_sql_lit(c)});
        """
    )

    mart_rows: list[str] = [
        f"(1, 1, {_sql_lit(baseline_week)}, {_sql_lit(b)}, {_sql_lit(s0)}, "
        f"{_sql_lit('baseline')}, {pack.baseline_horizon}, {_sql_lit(ca0)})",
        f"(2, 1, {_sql_lit(baseline_week)}, {_sql_lit(b)}, {_sql_lit(s1)}, "
        f"{_sql_lit('baseline')}, {pack.baseline_horizon}, {_sql_lit(ca1)})",
        f"(3, 2, {_sql_lit(baseline_week)}, {_sql_lit(b)}, {_sql_lit(s0)}, "
        f"{_sql_lit('baseline')}, {pack.baseline_horizon}, {_sql_lit(ca0)})",
        f"(4, 2, {_sql_lit(baseline_week)}, {_sql_lit(b)}, {_sql_lit(s1)}, "
        f"{_sql_lit('baseline')}, {pack.baseline_horizon}, {_sql_lit(ca1)})",
    ]
    bug_rows: list[str] = []
    pipe_rows: list[str] = []

    if scenario.root_cause_category == "product_bug":
        bad_version = scenario.recent_changes[0]["summary"].split("version ")[1].split(" ")[0]
        good_version = "baseline"
        mart_rows += [
            f"(5, 1, {_sql_lit(incident_week)}, {_sql_lit(h)}, {_sql_lit(s0)}, "
            f"{_sql_lit(good_version)}, {pack.baseline_horizon}, {_sql_lit(ca0)})",
            f"(6, 1, {_sql_lit(incident_week)}, {_sql_lit(c)}, {_sql_lit(s1)}, "
            f"{_sql_lit(bad_version)}, {pack.baseline_horizon}, {_sql_lit(ca1)})",
            f"(7, 2, {_sql_lit(incident_week)}, {_sql_lit(h)}, {_sql_lit(s0)}, "
            f"{_sql_lit(good_version)}, {pack.baseline_horizon}, {_sql_lit(ca1)})",
            f"(8, 2, {_sql_lit(incident_week)}, {_sql_lit(c)}, {_sql_lit(s1)}, "
            f"{_sql_lit(bad_version)}, {pack.baseline_horizon}, {_sql_lit(ca0)})",
        ]
        bug_rows += [
            f"(1, 1, {_sql_lit(incident_week)}, {_sql_lit(s0)}, {_sql_lit(good_version)}, "
            f"{_sql_lit(h)})",
            f"(2, 1, {_sql_lit(incident_week)}, {_sql_lit(s1)}, {_sql_lit(bad_version)}, "
            f"{_sql_lit(c)})",
            f"(3, 2, {_sql_lit(incident_week)}, {_sql_lit(s0)}, {_sql_lit(good_version)}, "
            f"{_sql_lit(h)})",
            f"(4, 2, {_sql_lit(incident_week)}, {_sql_lit(s1)}, {_sql_lit(bad_version)}, "
            f"{_sql_lit(c)})",
        ]
    elif scenario.root_cause_category == "data_pipeline_artifact":
        mart_rows += [
            f"(5, 1, {_sql_lit(incident_week)}, {_sql_lit(m)}, {_sql_lit(s0)}, "
            f"{_sql_lit('baseline')}, {pack.baseline_horizon}, {_sql_lit(ca0)})",
            f"(6, 1, {_sql_lit(incident_week)}, {_sql_lit(m)}, {_sql_lit(s1)}, "
            f"{_sql_lit('baseline')}, {pack.baseline_horizon}, {_sql_lit(ca1)})",
            f"(7, 2, {_sql_lit(incident_week)}, {_sql_lit(m)}, {_sql_lit(s0)}, "
            f"{_sql_lit('baseline')}, {pack.baseline_horizon}, {_sql_lit(ca0)})",
            f"(8, 2, {_sql_lit(incident_week)}, {_sql_lit(m)}, {_sql_lit(s1)}, "
            f"{_sql_lit('baseline')}, {pack.baseline_horizon}, {_sql_lit(ca1)})",
        ]
        bug_rows += [
            f"(1, 1, {_sql_lit(incident_week)}, {_sql_lit(s0)}, {_sql_lit('baseline')}, "
            f"{_sql_lit(h)})",
            f"(2, 1, {_sql_lit(incident_week)}, {_sql_lit(s1)}, {_sql_lit('baseline')}, "
            f"{_sql_lit(h)})",
            f"(3, 2, {_sql_lit(incident_week)}, {_sql_lit(s0)}, {_sql_lit('baseline')}, "
            f"{_sql_lit(h)})",
            f"(4, 2, {_sql_lit(incident_week)}, {_sql_lit(s1)}, {_sql_lit('baseline')}, "
            f"{_sql_lit(h)})",
        ]
        unmapped_status = scenario.recent_changes[1]["summary"].split("'")[1]
        pipe_rows += [
            f"(1, 1, {_sql_lit(incident_week)}, {_sql_lit(unmapped_status)}, 0)",
            f"(2, 2, {_sql_lit(incident_week)}, {_sql_lit(unmapped_status)}, 0)",
        ]
    else:
        mart_rows += [
            f"(5, 1, {_sql_lit(incident_week)}, {_sql_lit(b)}, {_sql_lit(s0)}, "
            f"{_sql_lit('baseline')}, {pack.baseline_horizon}, {_sql_lit(ca0)})",
            f"(6, 1, {_sql_lit(incident_week)}, {_sql_lit(b)}, {_sql_lit(s1)}, "
            f"{_sql_lit('baseline')}, {pack.baseline_horizon}, {_sql_lit(ca0)})",
            f"(7, 2, {_sql_lit(incident_week)}, {_sql_lit(b)}, {_sql_lit(s0)}, "
            f"{_sql_lit('baseline')}, {pack.baseline_horizon}, {_sql_lit(ca1)})",
            f"(8, 2, {_sql_lit(incident_week)}, {_sql_lit(b)}, {_sql_lit(s1)}, "
            f"{_sql_lit('baseline')}, {pack.baseline_horizon}, {_sql_lit(ca1)})",
            f"(9, 3, {_sql_lit(incident_week)}, {_sql_lit(c)}, {_sql_lit(s0)}, "
            f"{_sql_lit('baseline')}, {pack.long_horizon}, {_sql_lit(ca0)})",
            f"(10, 4, {_sql_lit(incident_week)}, {_sql_lit(c)}, {_sql_lit(s1)}, "
            f"{_sql_lit('baseline')}, {pack.long_horizon}, {_sql_lit(ca1)})",
        ]

    con.execute(f"INSERT INTO {pack.mart_table} VALUES " + ", ".join(mart_rows) + ";")
    if bug_rows:
        con.execute(f"INSERT INTO {pack.bug_table} VALUES " + ", ".join(bug_rows) + ";")
    if pipe_rows:
        con.execute(f"INSERT INTO {pack.pipe_table} VALUES " + ", ".join(pipe_rows) + ";")
    return con


def generate_multidomain_incident_scenarios(
    split: SplitType = "train",
    count: int = 12,
    base_seed: int = 1337,
) -> list[IncidentScenario]:
    """Generate `count` deterministic multi-domain scenarios across all root causes."""
    return [
        build_multidomain_scenario(
            seed=base_seed + idx,
            split=split,
            cause_override=CAUSE_CATEGORIES[idx % len(CAUSE_CATEGORIES)],
        )
        for idx in range(count)
    ]
