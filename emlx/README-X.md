# emlx-x

EMLX built against `../mlx-x` (override with `MLX_X_SOURCE`; build cache in
`~/Library/Caches/mlx-x`). The application is still `:emlx` and the modules are
still `EMLX`, so it drops in with `{:emlx, path: "../emlx-x", override: true}`.

## Compiler options

- `replay: true` — the first call of a compiled function runs normally, the second
  is recorded, and later calls with the same input layout replay the recording
  (see mlx-x). `EMLX.replay_status/0` lists each program's state:
  `{:recorded, dispatches, intermediate_bytes}`, `{:refused, reason}` or `{:warming, calls}`.
  `EMLX.replay_kernels/0` lists each recording's kernels, `{kernel_name, dispatches}`
  in the order each is first used.
- `donate: [argument indexes]` — the tensors of those arguments are handed to the
  call and deallocated by it, so the call may write their memory in place. Callers
  must not use or free them afterwards.

Calls with either option submit their inputs and outputs to the GPU without
waiting, so a caller can start the next call while this one runs.

`EMLX.Backend` reads (`Nx.to_number/1`, `Nx.to_binary/1`) wait only for the tensor
read, not for every queued GPU command.

`EMLX.Backend.from_file/5` reads a byte range of a file straight into a new MLX array
(one `pread` into its buffer), for loading weights without copying them through a binary.
