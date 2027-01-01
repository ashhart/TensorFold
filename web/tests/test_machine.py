from tensorfold_web import machine


def test_a_gb10_is_unified_memory_though_nvidia_smi_gives_none(monkeypatch):
    # the GX10 of 10 Oct 2026: nvidia-smi says "[N/A]" for the GB10's memory, the firmware names the machine
    monkeypatch.setattr(machine.platform, "system", lambda: "Linux")
    monkeypatch.setattr(machine.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(machine, "_query", lambda cmd: ("NVIDIA GB10, [N/A], 12.1\n", None))
    monkeypatch.setattr(machine.shutil, "which", lambda name: "/usr/bin/" + name)   # as if nvidia-smi were there
    monkeypatch.setattr(machine, "_product_name", lambda: "GX10")
    monkeypatch.setattr(machine, "_tensorfold_version", lambda: None)
    machine._reset()
    try:
        m = machine._detect()
    finally:
        machine._reset()
    assert m.backend == "cuda" and m.unified_memory is True and m.chip == "NVIDIA GB10 (GX10)"
    assert m.gpus[0].memory_bytes is None
    assert "sm_121" in m.backend_note and "273 GB/s" in m.backend_note


def test_oem_rtx_spark_sm121_detected_as_unified_memory(monkeypatch):
    monkeypatch.setattr(machine.platform, "system", lambda: "Linux")
    monkeypatch.setattr(machine.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(machine, "_query", lambda cmd: ("NVIDIA RTX Spark, [N/A], 12.1\n", None))
    monkeypatch.setattr(machine.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(machine, "_product_name", lambda: "RTX Spark OEM")
    monkeypatch.setattr(machine, "_tensorfold_version", lambda: None)
    machine._reset()
    try:
        m = machine._detect()
    finally:
        machine._reset()
    assert m.backend == "cuda" and m.unified_memory is True
    assert "sm_121" in m.backend_note and "273 GB/s" in m.backend_note


def test_cuda_floor_follows_the_native_archive():
    from tensorfold_web import machine

    assert machine.cuda_floor("x86_64") == (8, 6)          # RTX 3090 and the other Ampere cards
    assert machine.cuda_floor("aarch64") == (8, 9)


def test_a_stalled_nvidia_smi_is_asked_again_rather_than_remembered_as_no_gpu(monkeypatch):
    monkeypatch.setattr(machine.platform, "system", lambda: "Linux")
    monkeypatch.setattr(machine.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(machine.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(machine, "_product_name", lambda: "GX10")
    monkeypatch.setattr(machine, "_tensorfold_version", lambda: None)
    answers = [("", "nvidia-smi did not answer within 5 s"), ("", "nvidia-smi did not answer within 5 s"),
               ("NVIDIA GB10, [N/A], 12.1\n", None)]
    asked = []
    monkeypatch.setattr(machine, "_query", lambda cmd: asked.append(cmd[0]) or answers[len(asked) - 1])
    machine._reset()
    try:
        first = machine._detect()
        assert first.backend == "none" and "nvidia-smi did not answer" in first.backend_note
        assert machine._detect().backend == "none" and len(asked) == 2      # asked again, not remembered
        assert machine._detect().backend == "cuda" and len(asked) == 3
        assert machine._detect().backend == "cuda" and len(asked) == 3      # a good answer is kept
    finally:
        machine._reset()


def _fake_sysfs(root, cards):
    """A sysfs tree with AMD cards: (pci address, VRAM GiB, used GiB, gfx_target_version or 0)."""

    for addr, total, used, gfx in cards:
        dev = root / "bus/pci/devices" / addr
        dev.mkdir(parents=True)
        (dev / "vendor").write_text("0x1002\n")
        (dev / "mem_info_vram_total").write_text(str(total * 1024**3))
        (dev / "mem_info_vram_used").write_text(str(used * 1024**3))
        (dev / "product_name").write_text(f"Radeon {total} GB\n")
        if gfx:
            node = root / "class/kfd/kfd/topology/nodes" / addr[5:7]
            node.mkdir(parents=True)
            loc = (int(addr[5:7], 16) << 8) | (int(addr[8:10], 16) << 3) | int(addr[11], 16)
            (node / "properties").write_text(f"cpu_cores_count 0\ngfx_target_version {gfx}\nlocation_id {loc}\n")


def _linux(monkeypatch, nvidia: str | None):
    monkeypatch.setattr(machine.platform, "system", lambda: "Linux")
    monkeypatch.setattr(machine.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(machine.shutil, "which", lambda name: "/usr/bin/" + name if nvidia else None)
    monkeypatch.setattr(machine, "_query", lambda cmd: (nvidia or "", None))
    monkeypatch.setattr(machine, "_product_name", lambda: None)
    monkeypatch.setattr(machine, "_tensorfold_version", lambda: None)


def test_a_discrete_amd_card_is_a_hip_machine_with_its_vram_and_gfx_target(tmp_path, monkeypatch):
    from tensorfold_web import catalog, fit

    monkeypatch.undo()                                       # the real card_memory, not conftest's stand-in
    monkeypatch.setattr(machine, "SYSFS", tmp_path)
    _fake_sysfs(tmp_path, [("0000:0c:00.0", 1, 0, 0), ("0000:03:00.0", 32, 5, 120001)])   # an iGPU and an R9700
    _linux(monkeypatch, None)
    machine._reset()
    try:
        m = machine._detect()
    finally:
        machine._reset()
    assert m.backend == "hip" and m.chip == "Radeon 32 GB" and len(m.gpus) == 1
    assert m.gpus[0].memory_bytes == 32 * 1024**3 and m.gpus[0].compute_capability == "gfx1201"
    assert catalog.capacity_of(m) == fit.cuda_capacity(32 * 1024**3, unified=False)
    assert machine.card_memory(m) == {"name": "Radeon 32 GB", "total": 32 * 1024**3, "used": 5 * 1024**3}


def test_with_both_vendors_nvidia_stays_the_default_and_the_variable_picks_amd(tmp_path, monkeypatch):
    monkeypatch.setattr(machine, "SYSFS", tmp_path)
    _fake_sysfs(tmp_path, [("0000:03:00.0", 32, 5, 120001)])
    _linux(monkeypatch, "NVIDIA GeForce RTX 3090 Ti, 24564, 8.6\n")
    for wanted, backend in (("", "cuda"), ("amd", "hip")):
        monkeypatch.setenv("TENSORFOLD_WEB_GPU", wanted)
        machine._reset()
        try:
            assert machine._detect().backend == backend
        finally:
            machine._reset()
