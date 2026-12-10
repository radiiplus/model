"""Persistent JSON-lines WebGPU worker for the UEP coverage kernel."""

import base64
import json
import struct
import sys

WGSL = r"""
struct Params { tokens:u32, keys:u32 };
@group(0) @binding(0) var<storage,read> tokens:array<u32>;
@group(0) @binding(1) var<storage,read> keys:array<u32>;
@group(0) @binding(2) var<storage,read_write> output:array<u32>;
@group(0) @binding(3) var<storage,read> params:array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
  let i=id.x;if(i>=params[0]){return;}
  let a=tokens[i*2u];let b=tokens[i*2u+1u];var low=0u;var high=params[1];
  loop{if(low>=high){break;}let mid=(low+high)/2u;let x=keys[mid*2u];let y=keys[mid*2u+1u];
    if(x<a||(x==a&&y<b)){low=mid+1u;}else{high=mid;}}
  var found=0u;if(low<params[1]){if(keys[low*2u]==a&&keys[low*2u+1u]==b){found=1u;}}
  output[i]=found;
}
"""

SUM = r"""
struct Params { rows:u32, width:u32 };
@group(0) @binding(0) var<storage,read> values:array<f32>;
@group(0) @binding(1) var<storage,read_write> sums:array<f32>;
@group(0) @binding(2) var<storage,read> params:array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
  let row=id.x;if(row>=params[0]){return;}
  var total=0.0;
  for(var col=0u;col<params[1];col++){total+=values[row*params[1]+col];}
  sums[row]=total;
}
"""


def startup():
    import wgpu
    adapter = wgpu.gpu.request_adapter_sync(
        power_preference="high-performance", force_fallback_adapter=False
    )
    if adapter is None:
        raise RuntimeError("wgpu-py found no adapter")
    info = dict(adapter.info)
    kind = str(info.get("adapter_type", "")).lower()
    if kind == "cpu" or "cpu" in str(info.get("device", "")).lower():
        raise RuntimeError("wgpu-py selected a CPU adapter, not a GPU")
    wgpu.utils.preconfigure_default_device("uep benchmark coverage", adapter=adapter)
    device = wgpu.utils.get_default_device()
    return wgpu, device, f"{info.get('device', 'GPU')} ({info.get('backend_type', 'unknown')})"


def execute(wgpu, device, request):
    from wgpu.utils.compute import compute_with_buffers

    if request.get("op") == "sum":
        rows = int(request["rows"])
        width = int(request["width"])
        values = base64.b64decode(request["values"], validate=True)
        if rows < 1 or width < 1 or len(values) != rows * width * 4:
            raise RuntimeError("GPU sum matrix does not match its declared shape")
        params = struct.pack("<II", rows, width)
        output = compute_with_buffers(
            {0: values, 2: params},
            {1: (rows, "f")},
            SUM,
            n=((rows + 63) // 64, 1, 1),
        )
        sums = [float(value) for value in output[1]]
        return {"values": sums, "bytes": len(values) + rows * 4}

    tokens = int(request["token.count"])
    keys = int(request["key.count"])
    limit = int(request["batch.bytes"])
    words = base64.b64decode(request["tokens"], validate=True)
    data = base64.b64decode(request["keys"], validate=True)
    if sys.byteorder != "little":
        raise RuntimeError("IPC hash buffers require little-endian host representation")
    if len(words) != tokens * 8 or len(data) != keys * 8:
        raise RuntimeError("IPC buffer lengths do not match their declared token/key counts")
    if not tokens:
        return {"covered": 0, "batches": 0, "bytes": 0, "device": str(device.adapter_info.get("device", "GPU"))}
    size = len(data)
    per = (limit - size) // 12
    if per < 1:
        raise RuntimeError("GPU lexicon exceeds the configured byte batch budget")

    covered = 0
    batches = 0
    total = size
    for start in range(0, tokens, per):
        count = min(per, tokens - start)
        chunk = words[start * 8:(start + count) * 8]
        params = struct.pack("<II", count, keys)
        out = compute_with_buffers(
            {0: chunk, 1: data, 3: params},
            {2: (count, "I")},
            WGSL,
            n=((count + 63) // 64, 1, 1),
        )
        covered += sum(out[2])
        batches += 1
        total += len(chunk) + count * 4
    return {
        "covered": covered,
        "batches": batches,
        "bytes": total,
        "device": str(device.adapter_info.get("device", "GPU")),
    }


def main():
    try:
        wgpu, device, name = startup()
        print(json.dumps({"type": "ready", "backend": "python.gpu.ipc", "device": name}), flush=True)
    except Exception as error:
        print(json.dumps({"type": "unavailable", "error": str(error)}), flush=True)
        return 2

    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("op") == "close":
                print(json.dumps({"id": request.get("id"), "closed": True}), flush=True)
                return 0
            if request.get("op") not in ("coverage", "sum"):
                raise ValueError("unsupported worker operation")
            result = execute(wgpu, device, request)
            print(json.dumps({"id": request["id"], **result}), flush=True)
        except Exception as error:
            print(json.dumps({"id": request.get("id") if "request" in locals() else None, "error": str(error)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
