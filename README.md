# nanollm

From-scratch Llama-style LLM inference engine in modern C++17.
No external ML or math libraries — tensors, matmul, norms, attention primitives, and decode logic are implemented in-tree.

## Status

Phase 0: tensor core + numeric ops + unit tests.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Layout

- `include/nanollm/` — public headers (`types`, `tensor`, `ops`)
- `src/` — implementations
- `tests/` — zero-dependency test harness and numeric proofs

## License

TBD
