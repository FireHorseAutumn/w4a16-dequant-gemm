#include "kv_next_gates.cuh"

int main() {
  const auto result = w4::test::run_kv_next_gates();
  return result.fails ? 1 : 0;
}
