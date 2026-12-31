# What comes from HARMONY and WISEPACK

The way ROS 2 reaches FIWARE here, Fast DDS into Orion-LD's own DDS module with
no program in between, is the architecture of two earlier HPC projects.  Both
were read at the revisions below; nothing is fetched from them at run time.

| Project | Revision | Files read |
| --- | --- | --- |
| [HARMONY](https://github.com/hpcbg/harmony) | `9deb9a247ecb8c16ec0f7fc1795b339619b165f1` | `docs/dds_native_contract.md`, `ros2-xarm-pack-bottle/ros2_ws/src/fiware_bridge/dds/`, `run_vulcanexus_dds_validation.sh`, `validate_dds_native_demo.sh`, `validate_dds_command_flow.sh` |
| [WISEPACK](https://github.com/hpcbg/wisepack) | `d0df46aeef776aea0c414699dd335022fccc44bb` | `wisepack_ws/src/wisepack_fiware/dds/`, `run_vulcanexus_wisepack.sh`, `validate_fiware_action_log.sh`, `scripts/measure_dds_fiware_latency.py` |

## Adapted

| Here | From | Kept | Changed |
| --- | --- | --- | --- |
| `mapping.py` | both `generate_config.py` | the document's shape, `/a/b` to `rt/a/b`, the bridgeable `std_msgs`, the reserved leaf `status`, WISEPACK's rule that an unbridgeable topic is an error | topics from `manifest.py`, expanded for the fleet; the domain is the stack's own; an allowlist; no Int64 |
| `docker-compose.yml`, services `orion` and `ros2-*` | both `docker-compose.dds.yml` | broker image, `-wip dds -mongocOnly`, the mapping at `/root/.orionld`, `eprosima/vulcanexus:jazzy-desktop` | a private Docker network with UDP instead of the host's network and IPC; database and broker stay unreachable from outside |
| `values.py`, `health.py` | HARMONY `validate_dds_native_demo.sh` | an attribute is real, `"uninitialized"` or missing, and only the first is a sample | missing type information and stale values are told apart too |
| `sandbox.py` | HARMONY `validate_dds_command_flow.sh` | a PATCH of the attribute with `{"data": ...}` goes out as a ROS 2 message | signature, expiry, one execution per id, a correlated answer on an entity of its own |
| `scripts/measure_dds_latency.py` | both `measure_dds_fiware_latency.py` | the t0 to t3 time stamps on one monotonic clock, the PATCH measured from its start | HARVEST's topics; notifications are measured beside polling |

## Licence of the adapted parts

HARMONY's module and WISEPACK are published under the MIT License:

> Copyright (c) 2026 Kaloyan Yovchev (HARMONY, `ros2-xarm-pack-bottle`)
> Copyright (c) 2026 High Performance Creators Ltd (HPC) (WISEPACK)
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
