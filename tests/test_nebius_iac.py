"""Tests for Nebius AI Cloud Terraform & Ansible IaC integration."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from datetime import UTC
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
TF_DIR = REPO_ROOT / "infra" / "terraform" / "nebius"
ANSIBLE_DIR = REPO_ROOT / "infra" / "ansible"
NEBIUS_CTL = REPO_ROOT / "scripts" / "remote" / "nebius_ctl.sh"
MAKEFILE = REPO_ROOT / "Makefile"


def test_terraform_files_and_resources_present() -> None:
    """Verify all required Terraform files, resources, variables, and outputs exist."""
    required_files = [
        TF_DIR / "versions.tf",
        TF_DIR / "variables.tf",
        TF_DIR / "main.tf",
        TF_DIR / "outputs.tf",
        TF_DIR / "terraform.tfvars.example",
        TF_DIR / "templates" / "nebius_env.tftpl",
        TF_DIR / "templates" / "ansible_inventory.tftpl",
    ]
    for path in required_files:
        assert path.is_file(), f"Missing Terraform file: {path}"

    versions_text = (TF_DIR / "versions.tf").read_text(encoding="utf-8")
    assert "nebius/nebius" in versions_text

    variables_text = (TF_DIR / "variables.tf").read_text(encoding="utf-8")
    for var_name in (
        "parent_id",
        "region",
        "gpu_preset",
        "boot_disk_size_gb",
        "nvme_scratch_size_gb",
        "s3_bucket_name",
        "ssh_public_key_path",
        "instance_stopped",
        "enable_mlflow",
    ):
        assert f'variable "{var_name}"' in variables_text

    main_text = (TF_DIR / "main.tf").read_text(encoding="utf-8")
    for resource_type in (
        "nebius_vpc_v1_network",
        "nebius_vpc_v1_subnet",
        "nebius_vpc_v1_allocation",
        "nebius_iam_v1_service_account",
        "nebius_storage_v1_bucket",
        "nebius_msp_mlflow_v1alpha1_cluster",
        "nebius_compute_v1_disk",
        "nebius_compute_v1_instance",
    ):
        assert f'resource "{resource_type}"' in main_text
    assert (
        "stopped            = var.instance_stopped" in main_text
        or "stopped = var.instance_stopped" in main_text
    )
    assert "count               = var.enable_mlflow ? 1 : 0" in main_text

    outputs_text = (TF_DIR / "outputs.tf").read_text(encoding="utf-8")
    for out_name in (
        "nebius_instance_id",
        "nebius_ssh_host",
        "nebius_s3_bucket",
        "mlflow_tracking_uri",
    ):
        assert f'output "{out_name}"' in outputs_text


def test_nebius_env_template_matches_nebius_ctl() -> None:
    """Verify .env.nebius template exports every variable consumed by nebius_ctl.sh."""
    tpl_text = (TF_DIR / "templates" / "nebius_env.tftpl").read_text(encoding="utf-8")
    ctl_text = NEBIUS_CTL.read_text(encoding="utf-8")

    for env_key in (
        "NEBIUS_INSTANCE_ID",
        "NEBIUS_SSH_HOST",
        "NEBIUS_S3_BUCKET",
        "NEBIUS_RESULTS_DIR",
        "MLFLOW_TRACKING_URI",
    ):
        assert f"{env_key}=" in tpl_text
        assert env_key in ctl_text

    assert "UV_NO_SYNC=1" in tpl_text
    assert "SKIP_UV_SYNC=1" in tpl_text


def test_hf_token_resolution_and_idle_watchdog_guard() -> None:
    """Watchdog is lease-based (no pgrep); runtime resolves HF token; watchdog restarts."""
    watchdog_text = (REPO_ROOT / "scripts" / "remote" / "idle_watchdog.sh").read_text(
        encoding="utf-8"
    )
    assert "pgrep -f" not in watchdog_text
    assert ".pod_status.json" in watchdog_text
    assert ".pod_stop_reason.json" in watchdog_text
    assert ".env.runtime" in watchdog_text

    runtime_path = ANSIBLE_DIR / "roles" / "runtime" / "tasks" / "main.yml"
    runtime_data = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    names = [task.get("name") for task in runtime_data]
    resolve_name = "Resolve HF_TOKEN from controller environment or root .env"
    assert_name = "Assert HF_TOKEN is non-empty before writing VM .env"
    template_name = "Write runtime .env file for Tenet v3"
    for required in (resolve_name, assert_name, template_name):
        assert required in names, f"Missing runtime task: {required}"

    resolve_task = runtime_data[names.index(resolve_name)]
    resolve_src = yaml.safe_dump(resolve_task)
    assert "HF_TOKEN" in resolve_src
    assert ".env" in resolve_src
    assert resolve_task.get("no_log") is True

    assert_task = runtime_data[names.index(assert_name)]
    assert "tenet_hf_token | length >= 10" in yaml.safe_dump(assert_task)
    assert assert_task.get("no_log") is True

    template_task = runtime_data[names.index(template_name)]
    assert template_task["ansible.builtin.template"]["src"] == "env.j2"

    env_text = (ANSIBLE_DIR / "roles" / "runtime" / "templates" / "env.j2").read_text(
        encoding="utf-8"
    )
    assert "tenet_hf_token" in env_text

    guards_data = yaml.safe_load(
        (ANSIBLE_DIR / "roles" / "systemd_guards" / "tasks" / "main.yml").read_text(
            encoding="utf-8"
        )
    )
    watchdog_tasks = [
        task
        for task in guards_data
        if task.get("ansible.builtin.systemd", {}).get("name") == "tenet-idle-watchdog.service"
    ]
    assert watchdog_tasks, "expected a systemd task for tenet-idle-watchdog.service"
    assert watchdog_tasks[0]["ansible.builtin.systemd"]["state"] == "restarted"


def _write_watchdog_shims(bin_dir: Path, gpu_util: str) -> None:
    """Mocked nvidia-smi + nebius shims for functional watchdog tests."""
    nvidia_shim = bin_dir / "nvidia-smi"
    nvidia_shim.write_text(f"#!/usr/bin/env bash\necho {gpu_util}\n", encoding="utf-8")
    nvidia_shim.chmod(0o755)

    nebius_shim = bin_dir / "nebius"
    # The watchdog invokes `nebius --profile tenet-sa compute ...`, so match on
    # the full argument string rather than fixed positions.
    nebius_shim.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$*" == *"compute instance stop"* ]]; then\n'
        '  printf "%s\\n" "$*" >> "${WATCHDOG_STOP_LOG}"\n'
        "  exit 0\n"
        "fi\n"
        'if [[ "$*" == *"compute instance list"* ]]; then\n'
        '  echo \'[{"metadata": {"id": "computeinstance-mock-123"}}]\'\n'
        "  exit 0\n"
        "fi\n"
        "exit 1\n",
        encoding="utf-8",
    )
    nebius_shim.chmod(0o755)


def _write_watchdog_env(tmp_path: Path) -> tuple[Path, Path]:
    """Build a fake tenet workdir + results dir; returns (workdir, results_dir)."""
    workdir = tmp_path / "tenet-lab"
    results_dir = workdir / "results"
    results_dir.mkdir(parents=True)
    scripts = tmp_path / "scripts-remote"
    scripts.mkdir()
    shutil.copy(REPO_ROOT / "scripts" / "remote" / "idle_watchdog.sh", scripts / "idle_watchdog.sh")
    return workdir, results_dir


def _watchdog_subprocess_env(tmp_path: Path, bin_dir: Path, results_dir: Path) -> dict:
    env = dict(subprocess.os.environ)
    env.update(
        {
            "PATH": f"{bin_dir}:{env['PATH']}",
            # Pin HOME so the watchdog's PATH prefix ($HOME/.nebius/bin) resolves
            # to the mocked shims instead of a real Nebius CLI installation.
            "HOME": str(tmp_path / "home"),
            "TENET_WORKDIR": str(tmp_path),
            "RESULTS_DIR": str(results_dir),
            "WATCHDOG_STOP_LOG": str(tmp_path / "stop.log"),
        }
    )
    return env


def test_idle_watchdog_functional_lease_and_shutdown(tmp_path: Path) -> None:
    """Active lease suppresses shutdown; expired lease with idle GPU stops the instance."""
    import time
    from datetime import datetime

    # Place the shims in $HOME/.nebius/bin, which idle_watchdog.sh prepends to
    # PATH ahead of any real nebius/nvidia-smi binaries on the host.
    bin_dir = tmp_path / "home" / ".nebius" / "bin"
    bin_dir.mkdir(parents=True)
    workdir, results_dir = _write_watchdog_env(tmp_path)
    env = _watchdog_subprocess_env(tmp_path, bin_dir, results_dir)
    env_file = tmp_path / ".env.runtime"
    env_file.write_text("NEBIUS_INSTANCE_ID=\nNEBIUS_PROJECT_ID=project-mock\n", encoding="utf-8")

    script = tmp_path / "scripts-remote" / "idle_watchdog.sh"

    def run_watchdog(max_idle: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(script), max_idle, "5"],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )

    # --- Case 1: active lease (RUNNING, fresh, live supervisor pid) keeps the VM up.
    now_iso = datetime.now(UTC).isoformat()
    (results_dir / ".pod_status.json").write_text(
        json.dumps(
            {
                "status": "RUNNING",
                "supervisor_pid": subprocess.os.getpid(),
                "updated_at": now_iso,
                "last_progress_at": now_iso,
            }
        ),
        encoding="utf-8",
    )
    # nvidia-smi reports idle GPU; watchdog loops, lease resets IDLE_COUNT.
    _write_watchdog_shims(bin_dir, "1")
    # One idle tick would trigger shutdown (MAX_IDLE_MINUTES=1); kill during the
    # 60s sleep and verify no stop reason / no API stop call happened.
    proc = subprocess.Popen(
        ["bash", str(script), "1", "5"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
    assert not (results_dir / ".pod_stop_reason.json").exists()
    assert not (tmp_path / "stop.log").exists()

    # --- Case 2: expired lease (stale updated_at) + idle GPU -> shutdown via Nebius API.
    stale_iso = datetime.fromtimestamp(time.time() - 3600, tz=UTC).isoformat()
    (results_dir / ".pod_status.json").write_text(
        json.dumps(
            {
                "status": "RUNNING",
                "supervisor_pid": subprocess.os.getpid(),
                "updated_at": stale_iso,
                "last_progress_at": stale_iso,
            }
        ),
        encoding="utf-8",
    )
    result = run_watchdog("1")
    assert result.returncode == 0, result.stderr
    stop_reason = json.loads((results_dir / ".pod_stop_reason.json").read_text())
    assert stop_reason["actor"] == "idle_watchdog"
    assert stop_reason["reason"] == "idle_gpu"
    assert stop_reason["instance_id"] == "computeinstance-mock-123"
    assert "T" in stop_reason["timestamp_utc"]
    stop_log = (tmp_path / "stop.log").read_text(encoding="utf-8")
    assert "instance stop" in stop_log
    assert "computeinstance-mock-123" in stop_log


def test_ansible_structure_and_roles() -> None:
    """Verify Ansible config, playbook, and all 3 roles/templates are valid YAML & complete."""
    assert (ANSIBLE_DIR / "ansible.cfg").is_file()
    playbook_path = ANSIBLE_DIR / "playbook.yml"
    assert playbook_path.is_file()

    playbook_data = yaml.safe_load(playbook_path.read_text(encoding="utf-8"))
    assert isinstance(playbook_data, list) and len(playbook_data) == 1
    assert playbook_data[0]["roles"] == ["nvme_scratch", "runtime", "systemd_guards"]

    for role in ("nvme_scratch", "runtime", "systemd_guards"):
        tasks_path = ANSIBLE_DIR / "roles" / role / "tasks" / "main.yml"
        assert tasks_path.is_file(), f"Missing role tasks: {tasks_path}"
        parsed = yaml.safe_load(tasks_path.read_text(encoding="utf-8"))
        assert isinstance(parsed, list) and len(parsed) > 0

    runtime_tpl = ANSIBLE_DIR / "roles" / "runtime" / "templates"
    env_j2 = (runtime_tpl / "env.j2").read_text(encoding="utf-8")
    for key in (
        "UV_NO_SYNC=1",
        "SKIP_UV_SYNC=1",
        "HF_TOKEN=",
        "MLFLOW_TRACKING_URI=",
        "NEBIUS_S3_BUCKET=",
    ):
        assert key in env_j2

    guard_tpl = ANSIBLE_DIR / "roles" / "systemd_guards" / "templates"
    s3_timer = (guard_tpl / "tenet-s3-sync.timer.j2").read_text(encoding="utf-8")
    assert "OnUnitActiveSec=60s" in s3_timer

    s3_service = (guard_tpl / "tenet-s3-sync.service.j2").read_text(encoding="utf-8")
    assert "nebius_ctl.sh s3-sync-up" in s3_service

    watchdog_service = (guard_tpl / "tenet-idle-watchdog.service.j2").read_text(encoding="utf-8")
    assert "idle_watchdog.sh" in watchdog_service
    assert "NEBIUS_INSTANCE_ID=" in watchdog_service


def test_makefile_nebius_iac_targets() -> None:
    """Verify Makefile exposes nebius-up, nebius-down, and nebius-iac-validate."""
    mk_text = MAKEFILE.read_text(encoding="utf-8")
    for target in ("nebius-up:", "nebius-down:", "nebius-iac-validate:"):
        assert target in mk_text


def test_s3_sync_down_uses_local_results_dir_not_vm_path(tmp_path: Path) -> None:
    """s3-sync-down must not mkdir /mnt/nvme on macOS: it uses NEBIUS_LOCAL_RESULTS_DIR."""
    local_results = tmp_path / "results"
    env = {
        "PATH": subprocess.os.environ["PATH"],
        "HOME": str(tmp_path),
        "NEBIUS_RESULTS_DIR": "/mnt/nvme/tenet-lab/results",
        "NEBIUS_LOCAL_RESULTS_DIR": str(local_results),
        "AWS_ACCESS_KEY_ID": "",
    }
    res = subprocess.run(
        ["bash", str(NEBIUS_CTL), "s3-sync-down"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"nebius_ctl.sh s3-sync-down failed:\n{res.stderr}"
    assert local_results.is_dir(), "NEBIUS_LOCAL_RESULTS_DIR was not created"
    assert not Path("/mnt/nvme/tenet-lab/results").is_dir()


def test_makefile_passes_nebius_local_results_dir_for_s3_sync_down() -> None:
    """Makefile s3-sync-down invocations set NEBIUS_LOCAL_RESULTS_DIR to a local path."""
    mk_text = MAKEFILE.read_text(encoding="utf-8")
    assert "NEBIUS_LOCAL_RESULTS_DIR" in mk_text
    for target in ("nebius-wait-and-stop:", "nebius-s3-pull:"):
        assert target in mk_text
    assert 'NEBIUS_LOCAL_RESULTS_DIR="$(POD_LOCAL_DIR)/results"' in mk_text
    assert 'NEBIUS_LOCAL_RESULTS_DIR="$(CURDIR)/results"' in mk_text
    for line in mk_text.splitlines():
        if "nebius_ctl.sh s3-sync-down" in line:
            assert "NEBIUS_LOCAL_RESULTS_DIR=" in line


def test_github_actions_nebius_workflow() -> None:
    """Verify .github/workflows/nebius-infra.yml is valid YAML with workflow_dispatch."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "nebius-infra.yml"
    assert wf_path.is_file()
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    # PyYAML parses bare `on:` as boolean True unless quoted
    on_block = wf.get("on") if "on" in wf else wf.get(True)
    assert isinstance(on_block, dict) and "workflow_dispatch" in on_block
    inputs = on_block["workflow_dispatch"]["inputs"]
    assert "action" in inputs and "gpu_preset" in inputs


def test_reconfigure_dry_run_plans_expected_fields() -> None:
    """DRY-RUN reconfigure prints the plan (preset, preemptibility, nvme, stop state)."""
    env = {
        "PATH": subprocess.os.environ["PATH"],
        "HOME": subprocess.os.environ["HOME"],
        "DRY_RUN": "1",
        "NEBIUS_INSTANCE_ID": "inst-dry-1",
        "NEBIUS_SSH_HOST": "",
    }
    res = subprocess.run(
        [
            "bash",
            str(NEBIUS_CTL),
            "reconfigure",
            "--preset",
            "wave2",
            "--preemptible",
            "--nvme-gib",
            "1860",
            "--running",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"reconfigure dry-run failed:\n{res.stderr}"
    assert (
        "DRY-RUN reconfigure: instance=inst-dry-1 platform=gpu-h200-sxm"
        " preset=8gpu-128vcpu-1600gb preemptible=1 nvme_gib=1860 stopped=false"
    ) in res.stdout


def test_reconfigure_rejects_unknown_preset(tmp_path: Path) -> None:
    """--preset must be wave1 or wave2; anything else fails before any API call."""
    env = {
        "PATH": subprocess.os.environ["PATH"],
        "HOME": str(tmp_path),
        "DRY_RUN": "1",
        "NEBIUS_INSTANCE_ID": "inst-x",
    }
    res = subprocess.run(
        ["bash", str(NEBIUS_CTL), "reconfigure", "--preset", "wave3"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    assert "wave1 or wave2" in res.stderr


def _write_nebius_shim(bin_dir: Path) -> None:
    """Fake `nebius` CLI: logs every invocation, serves canned JSON, no network."""
    shim = bin_dir / "nebius"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        "python3 -c 'import json, os, sys; "
        'open(os.environ["NEBIUS_SHIM_LOG"], "a").write(json.dumps(sys.argv[1:]) + "\\n")\' '
        '"$@"\n'
        'case "$1 $2 $3" in\n'
        '  "profile list") exit 0 ;;\n'
        '  "compute instance get") cat "$NEBIUS_SHIM_FIXTURES/instance.json" ;;\n'
        '  "compute disk get") cat "$NEBIUS_SHIM_FIXTURES/disk.json" ;;\n'
        '  "compute instance create") echo \'{"metadata": {"id": "inst-new-999"}}\' ;;\n'
        '  "compute instance get-by-name")'
        ' echo \'{"metadata": {"id": "inst-new-999"}}\' ;;\n'
        "  *) exit 0 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)


def _reconfigure_live_env(tmp_path: Path) -> dict:
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    instance = {
        "metadata": {"id": "inst-old-123", "parent_id": "project-abc"},
        "spec": {
            "service_account_id": "sa-xyz",
            "resources": {"platform": "gpu-h200-sxm", "preset": "1gpu-16vcpu-200gb"},
            "boot_disk": {"attach_mode": "READ_WRITE", "existing_disk": {"id": "disk-boot-1"}},
            "secondary_disks": [
                {
                    "attach_mode": "READ_WRITE",
                    "device_id": "nvme-scratch",
                    "existing_disk": {"id": "disk-nvme-1"},
                }
            ],
            "network_interfaces": [
                {
                    "name": "eth0",
                    "subnet_id": "subnet-1",
                    "ip_address": {},
                    "public_ip_address": {"allocation_id": "alloc-1", "static": False},
                }
            ],
            "cloud_init_user_data": "#cloud-config\n",
        },
        "status": {"state": "STOPPED"},
    }
    disk = {"spec": {"size_gibibytes": 1023}}
    (fixtures / "instance.json").write_text(json.dumps(instance), encoding="utf-8")
    (fixtures / "disk.json").write_text(json.dumps(disk), encoding="utf-8")

    env_file = tmp_path / "env.nebius"
    env_file.write_text(
        "NEBIUS_INSTANCE_ID=inst-old-123\nNEBIUS_SSH_HOST=1.2.3.4\n",
        encoding="utf-8",
    )
    hosts_file = tmp_path / "hosts.yml"
    hosts_file.write_text(
        "all:\n"
        "  children:\n"
        "    nebius-gpu:\n"
        "      hosts:\n"
        "        gpu-vm:\n"
        "          ansible_host: 1.2.3.4\n"
        "          nebius_instance_id: inst-old-123\n",
        encoding="utf-8",
    )

    env = {
        "PATH": f"{tmp_path / 'bin'}:{subprocess.os.environ['PATH']}",
        "HOME": str(tmp_path),
        "NEBIUS_INSTANCE_ID": "inst-old-123",
        "NEBIUS_SHIM_LOG": str(tmp_path / "shim.log"),
        "NEBIUS_SHIM_FIXTURES": str(fixtures),
        "NEBIUS_ENV_FILE": str(env_file),
        "NEBIUS_ANSIBLE_HOSTS_FILE": str(hosts_file),
    }
    return env


def test_reconfigure_live_switches_to_wave2_preemptible(tmp_path: Path) -> None:
    """Live reconfigure: resize NVMe, recreate shell, update env + hosts files."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_nebius_shim(bin_dir)

    env = _reconfigure_live_env(tmp_path)
    log_path = Path(env["NEBIUS_SHIM_LOG"])
    env_file = Path(env["NEBIUS_ENV_FILE"])
    hosts_file = Path(env["NEBIUS_ANSIBLE_HOSTS_FILE"])

    res = subprocess.run(
        [
            "bash",
            str(NEBIUS_CTL),
            "reconfigure",
            "--preset",
            "wave2",
            "--preemptible",
            "--nvme-gib",
            "1860",
            "--running",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"live reconfigure failed:\n{res.stdout}\n{res.stderr}"

    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    flat = "\n".join(" ".join(c) for c in calls)

    assert "compute disk update --id disk-nvme-1 --size-gibibytes 1860" in flat
    assert "compute instance delete --id inst-old-123" in flat
    assert "compute instance create" in flat
    # Instance started STOPPED -> no stop call; want_stopped=false handled at create time.
    assert "compute instance stop" not in flat

    create_call = next(c for c in calls if c[1:3] == ["instance", "create"])
    payload = json.loads(next(a for a in create_call if a.lstrip().startswith("{")))
    spec = payload["spec"]
    assert spec["preemptible"] == {"on_preemption": "STOP"}
    assert spec["follows_spot_price"] == {}
    assert spec["recovery_policy"] == "FAIL"
    assert spec["resources"] == {"platform": "gpu-h200-sxm", "preset": "8gpu-128vcpu-1600gb"}
    assert spec["boot_disk"]["existing_disk"]["id"] == "disk-boot-1"
    assert spec["secondary_disks"][0]["existing_disk"]["id"] == "disk-nvme-1"
    assert payload["metadata"]["parent_id"] == "project-abc"

    env_text = env_file.read_text(encoding="utf-8")
    assert "NEBIUS_INSTANCE_ID=inst-new-999" in env_text
    assert "NEBIUS_PROJECT_ID=project-abc" in env_text
    assert "NEBIUS_SSH_HOST=1.2.3.4" in env_text  # other lines preserved

    hosts_data = yaml.safe_load(hosts_file.read_text(encoding="utf-8"))
    gpu_vars = hosts_data["all"]["children"]["nebius-gpu"]["hosts"]["gpu-vm"]
    assert gpu_vars["nebius_instance_id"] == "inst-new-999"
    assert gpu_vars["nebius_project_id"] == "project-abc"
    assert gpu_vars["ansible_host"] == "1.2.3.4"


def test_reconfigure_live_skips_resize_and_recreation_when_unchanged(tmp_path: Path) -> None:
    """Same preset/preemptible + equal nvme target: no delete/create, start only."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_nebius_shim(bin_dir)

    env = _reconfigure_live_env(tmp_path)
    log_path = Path(env["NEBIUS_SHIM_LOG"])

    res = subprocess.run(
        [
            "bash",
            str(NEBIUS_CTL),
            "reconfigure",
            "--preset",
            "wave1",
            "--on-demand",
            "--nvme-gib",
            "1023",
            "--running",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"live reconfigure failed:\n{res.stdout}\n{res.stderr}"

    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    flat = "\n".join(" ".join(c) for c in calls)
    assert "instance delete" not in flat
    assert "instance create" not in flat
    assert "disk update" not in flat
    assert "compute instance start --id inst-old-123" in flat


def test_cli_terraform_fmt_and_ansible_syntax() -> None:
    """Run terraform fmt -check and ansible-playbook --syntax-check when tools are installed."""
    if shutil.which("terraform"):
        res = subprocess.run(
            ["terraform", "fmt", "-check", "-recursive"],
            cwd=TF_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"terraform fmt failed:\n{res.stdout}\n{res.stderr}"

        if (TF_DIR / ".terraform").is_dir():
            val = subprocess.run(
                ["terraform", "validate"],
                cwd=TF_DIR,
                capture_output=True,
                text=True,
                check=False,
            )
            assert val.returncode == 0, f"terraform validate failed:\n{val.stdout}\n{val.stderr}"

    if shutil.which("ansible-playbook"):
        # Sandboxed environments may deny writes to ~/.ansible/tmp; point the
        # local temp dir at the system temp location instead.
        ans_env = dict(subprocess.os.environ)
        ans_env["ANSIBLE_LOCAL_TEMP"] = tempfile.mkdtemp(prefix="ansible-local-")
        ans = subprocess.run(
            ["ansible-playbook", "-i", "localhost,", "--syntax-check", "playbook.yml"],
            cwd=ANSIBLE_DIR,
            capture_output=True,
            text=True,
            check=False,
            env=ans_env,
        )
        assert ans.returncode == 0, f"ansible syntax-check failed:\n{ans.stdout}\n{ans.stderr}"


def test_reconfigure_works_when_service_account_id_is_null(tmp_path: Path) -> None:
    """Spot instances created without service_account_id (null) must reconfigure cleanly."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_nebius_shim(bin_dir)

    env = _reconfigure_live_env(tmp_path)
    inst_path = Path(env["NEBIUS_SHIM_FIXTURES"]) / "instance.json"
    inst = json.loads(inst_path.read_text(encoding="utf-8"))
    inst["spec"]["service_account_id"] = None
    inst["spec"]["preemptible"] = {"on_preemption": "STOP"}
    inst_path.write_text(json.dumps(inst), encoding="utf-8")

    res = subprocess.run(
        [
            "bash",
            str(NEBIUS_CTL),
            "reconfigure",
            "--preset",
            "wave2",
            "--preemptible",
            "--nvme-gib",
            "1860",
            "--running",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"reconfigure with null SA failed:\n{res.stdout}\n{res.stderr}"


def test_make_pod_launch_never_splits_semicolons_on_local_host(tmp_path: Path) -> None:
    """POD_CMD with `;` and `&&` must be passed to remote bash -c, never run on local Mac."""
    shim = tmp_path / "fake_harness"
    out_log = tmp_path / "harness_argv.json"
    canary = tmp_path / "canary_must_not_exist"
    shim.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"open({str(out_log)!r}, 'w').write(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)
    pod_cmd = f"set -a; touch {canary} && echo ok"
    res = subprocess.run(
        [
            "make",
            "pod-launch",
            f"HARNESS={shim}",
            "POD_HOST=ubuntu@1.2.3.4",
            f"POD_CMD={pod_cmd}",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"make pod-launch failed:\n{res.stdout}\n{res.stderr}"
    assert not canary.exists(), "POD_CMD executed locally on Mac instead of remote pod!"
    argv = json.loads(out_log.read_text(encoding="utf-8"))
    assert argv[-3:] == ["bash", "-c", pod_cmd]


def test_terraform_gpu_presets_include_h100_l40s_rtx6000() -> None:
    """variables.tf validates and main.tf wires every supported GPU preset tier."""
    variables_text = (TF_DIR / "variables.tf").read_text(encoding="utf-8")
    main_text = (TF_DIR / "main.tf").read_text(encoding="utf-8")

    expected = {
        "wave1": ("gpu-h200-sxm", "1gpu-16vcpu-200gb"),
        "wave2": ("gpu-h200-sxm", "8gpu-128vcpu-1600gb"),
        "h100": ("gpu-h100-sxm", "1gpu-16vcpu-200gb"),
        "l40s": ("gpu-l40s-d", "1gpu-16vcpu-96gb"),
        "rtx6000": ("gpu-rtx6000-a", "1gpu-24vcpu-218gb"),
    }
    for preset_name in expected:
        assert f'"{preset_name}"' in variables_text, f"variables.tf missing {preset_name}"

    for preset_name, (platform, tf_preset) in expected.items():
        block = re.search(
            r"\b" + re.escape(preset_name) + r"\s*=\s*\{(.*?)\}", main_text, re.DOTALL
        )
        assert block, f"main.tf missing preset block {preset_name}"
        body = block.group(1)
        assert re.search(rf'platform\s*=\s*"{re.escape(platform)}"', body)
        assert re.search(rf'preset\s*=\s*"{re.escape(tf_preset)}"', body)


def test_reconfigure_presets_and_rtx6000_region_guard(tmp_path: Path) -> None:
    """Dry-run reconfigure supports h100/l40s/rtx6000 and enforces the region lock."""
    base_env = {
        "PATH": subprocess.os.environ["PATH"],
        "HOME": str(tmp_path),
        "DRY_RUN": "1",
        "NEBIUS_INSTANCE_ID": "inst-preset-1",
        "NEBIUS_SSH_HOST": "",
    }

    def run_reconfigure(preset: str, *extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(NEBIUS_CTL), "reconfigure", "--preset", preset, *extra],
            cwd=REPO_ROOT,
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )

    cases = {
        "h100": ("gpu-h100-sxm", "1gpu-16vcpu-200gb", None),
        "l40s": ("gpu-l40s-d", "1gpu-16vcpu-96gb", None),
        "rtx6000": ("gpu-rtx6000-a", "1gpu-24vcpu-218gb", "eu-south1"),
    }
    for preset, (platform, tf_preset, region) in cases.items():
        if region:
            base_env["NEBIUS_REGION"] = region
        else:
            base_env.pop("NEBIUS_REGION", None)
        res = run_reconfigure(preset)
        assert res.returncode == 0, f"reconfigure --preset {preset} failed:\n{res.stderr}"
        assert platform in res.stdout
        assert tf_preset in res.stdout

    base_env["NEBIUS_REGION"] = "eu-north1"
    guard = run_reconfigure("rtx6000")
    assert guard.returncode != 0, "rtx6000 outside its regions must be rejected"
    assert "region" in guard.stderr.lower()

    allowed = run_reconfigure("rtx6000", "--allow-cross-region")
    assert allowed.returncode == 0, f"--allow-cross-region was rejected:\n{allowed.stderr}"
    assert "gpu-rtx6000-a" in allowed.stdout
    assert "1gpu-24vcpu-218gb" in allowed.stdout


def test_spot_advice_ranks_cheapest_high_availability_and_reports_serverless_quotas(
    tmp_path: Path,
) -> None:
    """spot-advice ranks by quota/availability/price and summarises serverless quotas."""
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    prices = {
        "items": [
            {
                "compute_instance": {"platform": "gpu-rtx6000-a", "region": "eu-north1"},
                "price": {"value": "1.70"},
            },
            {
                "compute_instance": {"platform": "gpu-h100-sxm", "region": "eu-north1"},
                "price": {"value": "1.878"},
            },
            {
                "compute_instance": {"platform": "gpu-h200-sxm", "region": "eu-north1"},
                "price": {"value": "2.50"},
            },
        ]
    }

    def advice_item(platform: str, vram: int) -> dict:
        return {
            "spec": {
                "region": "eu-north1",
                "compute_instance": {
                    "platform": platform,
                    "gpu_memory_gigabytes": vram,
                    "preset": {
                        "name": f"1gpu-{vram}gb",
                        "resources": {"gpu_count": 1},
                    },
                },
            },
            "status": {
                "available": 4,
                "preemptible": {"availability_level": "AVAILABILITY_LEVEL_HIGH"},
            },
        }

    advice = {
        "items": [
            advice_item("gpu-rtx6000-a", 96),
            advice_item("gpu-h100-sxm", 80),
            advice_item("gpu-h200-sxm", 141),
        ]
    }

    def quota_item(name: str, limit: int, state: str) -> dict:
        return {
            "metadata": {"name": name},
            "spec": {"region": "eu-north1", "limit": limit},
            "status": {"state": state},
        }

    quotas = {
        "items": [
            quota_item("compute.instance.gpu.rtx6000", 32, "ACTIVE"),
            quota_item("compute.instance.gpu.h100", 32, "ACTIVE"),
            quota_item("compute.instance.gpu.h200", 32, "ACTIVE"),
            quota_item("msp.cloudapps.gpu.h100", 16, "ACTIVE"),
            quota_item("msp.cloudapps.gpu.h200", 0, "PENDING"),
            quota_item("msp.cloudapps.gpu.l40s", 0, "PENDING"),
        ]
    }

    (fixtures / "prices.json").write_text(json.dumps(prices), encoding="utf-8")
    (fixtures / "advice.json").write_text(json.dumps(advice), encoding="utf-8")
    (fixtures / "quotas.json").write_text(json.dumps(quotas), encoding="utf-8")

    shim = bin_dir / "nebius"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        'case "$*" in\n'
        '  *"spot-price list"*) cat "$NEBIUS_SPOT_FIXTURES/prices.json" ;;\n'
        '  *"resource-advice list"*) cat "$NEBIUS_SPOT_FIXTURES/advice.json" ;;\n'
        '  *"quota-allowance list"*) cat "$NEBIUS_SPOT_FIXTURES/quotas.json" ;;\n'
        "  *) exit 0 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)

    env = {
        "PATH": f"{bin_dir}:{subprocess.os.environ['PATH']}",
        "HOME": str(tmp_path / "home"),
        "NEBIUS_SPOT_FIXTURES": str(fixtures),
    }

    def run_spot_advice(min_vram: int) -> dict:
        res = subprocess.run(
            ["bash", str(NEBIUS_CTL), "spot-advice", "--min-vram-gb", str(min_vram), "--json"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"spot-advice failed:\n{res.stdout}\n{res.stderr}"
        return json.loads(res.stdout)

    wide = run_spot_advice(80)
    assert wide["recommended"]["platform"] == "gpu-rtx6000-a"
    assert wide["candidates"][0]["spot_usd_per_hr"] == 1.70
    assert [c["platform"] for c in wide["candidates"]] == [
        "gpu-rtx6000-a",
        "gpu-h100-sxm",
        "gpu-h200-sxm",
    ]

    large = run_spot_advice(120)
    assert large["recommended"]["platform"] == "gpu-h200-sxm"
    assert [c["platform"] for c in large["candidates"]] == ["gpu-h200-sxm"]

    serverless = {q["name"]: q for q in wide["serverless_quotas"]}
    assert serverless["msp.cloudapps.gpu.h100"]["limit"] == 16
    assert serverless["msp.cloudapps.gpu.h100"]["active"] is True
    for pending in ("msp.cloudapps.gpu.h200", "msp.cloudapps.gpu.l40s"):
        assert serverless[pending]["limit"] == 0
        assert serverless[pending]["active"] is False
    assert serverless["msp.cloudapps.gpu.h200"]["state"] == "PENDING"


def test_scratch_offload_manifest_sync_and_verification(tmp_path: Path) -> None:
    """scratch-offload writes a manifest, syncs via s5cmd, and verifies object sizes."""
    source_dir = tmp_path / "materialized"
    ckpt_dir = source_dir / "ckpt-a"
    (ckpt_dir / "nested").mkdir(parents=True)
    weights = ckpt_dir / "model.safetensors"
    weights.write_bytes(b"weights")
    config = ckpt_dir / "nested" / "config.json"
    config.write_text('{"arch": "x"}', encoding="utf-8")
    expected_sizes = {
        "model.safetensors": weights.stat().st_size,
        "nested/config.json": config.stat().st_size,
    }

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    state_path = tmp_path / "s5cmd-state.json"
    shim = bin_dir / "s5cmd"
    shim.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "if '--endpoint-url' in args:\n"
        "    idx = args.index('--endpoint-url')\n"
        "    del args[idx:idx + 2]\n"
        "state_path = os.environ['OFFLOAD_STATE']\n"
        "state = json.load(open(state_path)) if os.path.exists(state_path) else {}\n"
        "if args and args[0] == 'sync':\n"
        "    src = args[1]\n"
        "    dest = args[2].rstrip('/')\n"
        "    src_dir = src[:-2] if src.endswith('/*') else src\n"
        "    for root, _dirs, names in os.walk(src_dir):\n"
        "        for name in names:\n"
        "            path = os.path.join(root, name)\n"
        "            rel = os.path.relpath(path, src_dir)\n"
        "            state[dest + '/' + rel] = os.path.getsize(path)\n"
        "    open(state_path, 'w').write(json.dumps(state))\n"
        "    sys.exit(0)\n"
        "if args and args[0] == 'ls':\n"
        "    target = args[1]\n"
        "    if target.endswith('/**'):\n"
        "        target = target[:-3]\n"
        "    prefix = target.rstrip('/') + '/'\n"
        "    for uri in sorted(state):\n"
        "        if uri.startswith(prefix):\n"
        "            print(f'{state[uri]} {uri}')\n"
        "    sys.exit(0)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)

    env = {
        "PATH": f"{bin_dir}:{subprocess.os.environ['PATH']}",
        "HOME": str(tmp_path),
        "AWS_ACCESS_KEY_ID": "test-key",
        "AWS_SECRET_ACCESS_KEY": "test-secret",
        "OFFLOAD_STATE": str(state_path),
    }
    args = [
        "bash",
        str(NEBIUS_CTL),
        "scratch-offload",
        "--source-dir",
        str(source_dir),
        "--s3-prefix",
        "s3://tenet-v3-artifacts/materialized",
        "--checkpoint",
        "ckpt-a",
    ]

    def run_offload(offload_env: dict, *extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [*args, *extra],
            cwd=REPO_ROOT,
            env=offload_env,
            capture_output=True,
            text=True,
            check=False,
        )

    res = run_offload(env)
    assert res.returncode == 0, f"scratch-offload failed:\n{res.stdout}\n{res.stderr}"
    manifest_path = ckpt_dir / "offload_manifest.json"
    assert manifest_path.is_file(), "offload_manifest.json was not written"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["checkpoint"] == "ckpt-a"
    assert manifest["file_count"] == 2
    sizes = {entry["relpath"]: entry["size_bytes"] for entry in manifest["files"]}
    assert sizes == expected_sizes
    assert manifest["total_bytes"] == sum(expected_sizes.values())

    state = json.loads(state_path.read_text(encoding="utf-8"))
    remote_key = "s3://tenet-v3-artifacts/materialized/ckpt-a/model.safetensors"
    assert remote_key in state
    state[remote_key] += 1
    state_path.write_text(json.dumps(state), encoding="utf-8")

    verify = run_offload(env, "--verify-only")
    assert verify.returncode != 0, "tampered remote size must fail verification"
    assert "SIZE MISMATCH" in verify.stderr

    no_creds = dict(env)
    no_creds.pop("AWS_ACCESS_KEY_ID")
    missing = run_offload(no_creds)
    assert missing.returncode != 0
    assert "AWS_ACCESS_KEY_ID" in missing.stderr


def test_ai_job_wrapper_dry_run_and_shim(tmp_path: Path) -> None:
    """ai-job dry-run plans without calls; live run forwards GPU/spot flags to create."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "nebius.log"
    shim = bin_dir / "nebius"
    shim.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$NEBIUS_AI_LOG"\nexit 0\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    env = {
        "PATH": f"{bin_dir}:{subprocess.os.environ['PATH']}",
        "HOME": str(tmp_path / "home"),
        "NEBIUS_AI_LOG": str(log_path),
    }
    args = [
        "bash",
        str(NEBIUS_CTL),
        "ai-job",
        "--name",
        "secgym-ts",
        "--image",
        "cr.eu-north1.nebius.cloud/e00/appsec:v1",
        "--gpu",
        "h100:1",
        "--spot",
        "--",
        "pytest",
        "-q",
    ]

    dry_env = dict(env)
    dry_env["DRY_RUN"] = "1"
    dry = subprocess.run(
        args, cwd=REPO_ROOT, env=dry_env, capture_output=True, text=True, check=False
    )
    assert dry.returncode == 0, dry.stderr
    assert "DRY-RUN ai-job" in dry.stdout
    dry_lines = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    assert "ai job create" not in dry_lines

    log_path.unlink(missing_ok=True)
    live = subprocess.run(args, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    assert live.returncode == 0, live.stderr
    lines = log_path.read_text(encoding="utf-8").splitlines()
    create_calls = [line for line in lines if "ai job create" in line]
    assert create_calls, f"nebius ai job create was not invoked: {lines}"
    create = create_calls[0]
    assert "--name secgym-ts" in create
    assert "--gpu h100:1" in create
    assert "--preemptible" in create
    assert "--follows-spot-price" in create
    assert "--container-command /bin/bash" in create
