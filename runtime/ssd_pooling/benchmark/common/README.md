# benchmark/common

Generic building blocks of the benchmark orchestrators (used by `benchmark/basic` and `benchmark/fanin`). Nothing here knows about a particular benchmark.

| file | runs on | purpose |
|---|---|---|
| `remote.sh` | the control host (bash, ssh, tar) | ssh to hosts / `localhost`, payload staging, `docker run`, stale + exit cleanup |
| `discover.py` | host (container) and control host, stdlib only | RDMA device / GID / IPv6 / NUMA / storage discovery and device pairing |
| `tests/` | unit tests | unit tests, fake sysfs/proc trees (`tests/fake_hosts.py`: `host_{a,b,c}` generated at test time) |

Everything is checked by black, `mypy --strict`, `shellcheck -x -P SCRIPTDIR`, `bash -n` and
`python -m unittest discover -s benchmark/common/tests` (which also checks
`benchmark/basic` and `benchmark/fanin`).

## remote.sh

A sourced library: it sets no shell options and runs nothing. Typical use:

```bash
export RM_PREFIX=nixl_ssd_pooling-foo RM_RUN_ID="$$" RM_WORKDIR="/tmp/nixl_ssd_pooling-foo-$$" RM_IMAGE=registry/img:tag
. benchmark/common/remote.sh
RM_MOUNTS=(-v /mnt/nvme0:/mnt/nvme0)          # optional extra docker run arguments
rm_init
rm_install_trap my_hook                     # EXIT: my_hook RC, then rm_teardown, same exit code
rm_check_hosts "$HOST_A" "$HOST_B"
rm_remove_stale "$HOST_A"; rm_remove_stale "$HOST_B"
rm_mktar payload-dir payload.tar            # payload-dir/ -> $RM_WORKDIR on the hosts
rm_stage "$HOST_A" payload.tar; rm_stage "$HOST_B" payload.tar
rm_start_container "$HOST_A" a; rm_start_container "$HOST_B" b
rm_in "$HOST_A" a 'cd "$RM_WORKDIR" && python3 node.py ...'   # script string, in container a
```

Hosts are ssh targets; the literal `localhost` is run with `bash -c` (no ssh).

| variable | meaning |
|---|---|
| `RM_PREFIX` (required) | >= 6 chars `[A-Za-z0-9._-]`. Container names `<prefix>-<run>-<name>`, labels `<prefix>=1` / `<prefix>.run=<run>`, `RM_WORKDIR` must contain it. Stale containers (label or name) and `/tmp/<prefix>-*` dirs are removed by `rm_remove_stale`, so never share a prefix with anything else |
| `RM_WORKDIR` (required) | payload dir on the hosts (also mounted into the containers at the same path); `out/` is created |
| `RM_RUN_ID` | defaults to `$$` |
| `RM_EXEC` | `docker` (default) or `direct` (the ssh target already is the container, no docker) |
| `RM_IMAGE` | image of `docker run` (docker mode) |
| `RM_DOCKER_RUN_ARGS` | default `--gpus all --shm-size=10gb --network=host --device=/dev/infiniband --ulimit memlock=-1:-1 --cap-add=IPC_LOCK --cap-add=NET_ADMIN --security-opt seccomp=unconfined`; `--init` is always added |
| `RM_MOUNTS` | bash array of extra `docker run` arguments (e.g. `-v dir:dir`) |
| `RM_LABELS` | extra labels `"k=v k2=v2"` |
| `RM_SSH_OPTS` | default `-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30` |
| `RM_CLEANUP` | `1` (default): payload dirs are removed at the end (containers always) |
| `RM_DRY_RUN` | `1`: every ssh/docker command is printed (`[dry-run] host: cmd`, `docker run on host: ...`) instead of run |
| `RM_TOOL` | name in error messages |

Functions: `rm_init`, `rm_ssh HOST CMD` (stdin passes through), `rm_in HOST NAME SCRIPT`,
`rm_cname NAME`, `rm_check_hosts HOST...`, `rm_remove_stale HOST`, `rm_mktar DIR TAR`,
`rm_stage HOST TAR`, `rm_start_container HOST NAME`, `rm_teardown`, `rm_install_trap [HOOK]`,
plus `rm_die`, `rm_step`, `rm_q` (quote words), `rm_sq` (single-quote a string).

The container is `docker run -d --init ... --entrypoint sleep IMAGE infinity`: `--init` makes
PID 1 reap exited children (without it a detached process that exited stays a zombie, which
`kill(pid, 0)` cannot tell from a running one; use `discover.pid_alive`).

## discover.py

Host side, one JSON document per host (run it in the container):

```
discover.py host --storage "/mnt/nvme0 /mnt/nvme1"
```

`rdma[]` -> `ports[]` (`active`, `link_layer`, `rate`, `gids[]` with `index`, `type` ("RoCE v2"),
`kind` (`ipv4` for IPv4-mapped GIDs, `ipv6`, `linklocal`), `addr`, `ula`, `netdev`,
`netdev_ipv6`), `numa`; `storage[]` (`exists`, `writable`, `free_bytes`, `fstype`, `numa`);
`hostname`, `kernel`, `cpus`, `mem_total_gib`, `numa_nodes`, `thp`, `tools`.

Control-host side, from two such documents:

```
discover.py pair --a A.json --b B.json [--family auto|ipv6|ipv4] [--pairs a0:b0,a1:b1] [--max-pairs 8]
```

prints a JSON list of pairs `{family, a_dev, a_port, a_gid, a_addr, a_netdev, a_numa, b_*}`.
Rules: only ACTIVE Ethernet ports with a RoCE v2 IPv6/IPv4-mapped GID are candidates; per port
the best GID per family (global before ULA, then lowest index); `auto` prefers IPv6 and falls
back to IPv4; a port of A is paired with a free port of B on the same /64 (IPv4: /24) first,
else with any free port that shares a family; `--pairs` is taken literally (error if unusable).

As a module (`sys.path.insert(0, ".../benchmark/common"); import discover`):
`discover_host`, `discover_rdma(sys_ib, inet6)`, `discover_storage`, `classify_gid`,
`candidates`, `options_for`, `choose_family`, `pair_devices(da, db, want, explicit, max_pairs)`
(raises `PairError`), `subnet`, `bracket` (IPv6 literal -> `[addr]`), `pid_alive(pid)`
(zombie-aware), `read`, `to_int`. Paths of sysfs/proc are parameters, which the tests use with
the trees generated by `tests/fake_hosts.py` (`python tests/fake_hosts.py OUTDIR` writes them; `--docs OUTDIR` writes the `host` documents `discover.py host` would print, used for the planners' tests and the orchestrators' dry runs). Runs with python >= 3.8 (no venv needed on the control host).

Orchestrators stage `discover.py` next to their `node.py` (see `benchmark/basic/run_two_host.sh`);
`node.py` imports it from its own directory or from `../common`.
