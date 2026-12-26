# Bounded fan-out, barriers and recovery

## Pack compatible inputs

`gb.batches` packs adjacent descriptors into lists, preserving order. Give
`weight` a positive integer cost such as samples or bytes. A change in
`group` ends a batch. A single overweight item raises before submission.
Choose an additional item cap when one input can be much smaller than the
others. For padded tensors, group by padded shape and charge the padded
size. Declare the corresponding stage workspace independently. To merge the
outputs of a preceding stage, use a [coalescing stage](coalescing.md).

```python
packed = gb.batches(records, limit=byte_limit, weight=lambda r: r.nbytes,
                    max_items=64, group=lambda r: r.shape)
for result in gb.run(packed, infer):
    save(result)
```

## Join expanded work

`gb.scatter` expands parents in the coordinator. The run consumes child
descriptors, scheduling all children through the same pipeline. A parent
with no children emits nothing. Each nonempty parent produces one result,
even if another parent has the same key. Keep expansions finite and supply
indivisible child descriptors. A splittable `Part` would invalidate the
one-result-per-child contract.

```python
from operator import add
import gateburner as gb

if __name__ == "__main__":
    for name, total in gb.scatter(
        [("a", [-1, 2]), ("b", [-4])], lambda pair: pair[1], abs,
        key=lambda pair: pair[0], initial=int, combine=add, window=2,
    ):
        print(name, total)
```

`initial` is a zero-argument factory. `combine(accumulator, value)` returns
the next accumulator. Ordered delivery preserves ties and noncommutative
updates but can delay a later group. Only one accumulator and bounded
in-flight metadata plus one lookahead child are needed. Use a compact
accumulator, as its memory is external to item admission. Labels and
workspace estimates apply to child descriptors.

For a global barrier, `gb.reduce_run(inputs, stage, initial=0, combine=add)`
folds the run into a single value. Here `initial` is a value. Set
`ordered=True` if the reduction depends on order. Start a subsequent run
after the barrier returns. Avoid nested pools or launching another run
while consuming the first.

## Commit before delivery

```python
from pathlib import Path
import gateburner as gb

if __name__ == "__main__":
    with gb.Checkpoint(Path("results.sqlite")) as db:
        for key, value in db.run([-3, 7], abs, key=lambda n: f"v1/{n}"):
            print("new", key, value)
        for key, value in db.items():
            print("all", key, value)
```

Use a local SQLite file and one coordinating writer. Replay the source
after failure or cancellation. Use a pure key function. IDs must be stable nonempty strings covering
the input generation, range, algorithm and configuration. Duplicate IDs
are skipped during submission. The source must retain uncommitted inputs.
Checkpointed inputs are indivisible. Use fixed ranges or checkpoint an
aggregate after joining all adaptive subranges. Each new result is committed
before being yielded, in completion order by default. Ordered delivery can
delay commits behind a slow task. Close a partially consumed iterator
before closing the database.

Return compact JSON records with string field names and finite numbers.
For large outputs, validate and atomically publish a versioned artifact,
then return its location and digest. External side effects must be
idempotent. A crash after an external write but before commit can repeat
the work. A crash after commit but before delivery leaves the record
available via `db.items()` in first-commit order. The database retains
all generations until retired by the application.

For custom barriers, `db.pending(inputs, key)` filters already committed
inputs. `db.commit(id, result)` returns true on first insertion, false for
an identical replay and raises for a conflicting payload. Avoid sharing
this connection with workers.
