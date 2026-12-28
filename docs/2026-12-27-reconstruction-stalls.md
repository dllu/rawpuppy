# Recovering stalled GB10 reconstructions

## December 26 export

The [streaks in DSCF6648](2026-12-27-cuda-export-verification.md) appeared
in the successful retry. The earlier interruption happened while the photo
was queued. The export logs, socket counters and file timestamps give this
sequence in Pacific time.

| Time | Observation |
| --- | --- |
| 17:14:52 | The first DSCF6648 client started. It received only the six-byte `ready\n` greeting. Its job directory had a lease and no Bayer or RGB file. |
| 17:15:53 | The worker for DSCF4938 sent its final tile progress update. All four inference slots were now stuck. |
| 21:07 | The two exports still lacked JPEGs. Three other inference connections were in `CLOSE-WAIT`. |
| 21:10 | The old reconstruction service exited. Both photos were still missing. A serial retry started a new service and completed DSCF4938 first. |
| 21:11:50 | The new DSCF6648 job was writing reconstructed RGB. There was still no JPEG. |
| 21:11:54–57 | Quality on TensorRT and the CUDA system-memory compositor produced the 8575 × 7623 JPEG. The recorded size of 12,798,846 bytes matches the damaged export. |

The batch exporter writes to a fresh temporary directory and publishes the
JPEG only after a successful CLI exit. The interrupted request had no pixels
to carry over. A subsequent December 27 export matched the clean reference
at every decoded pixel. The compositor verification remains useful because
restarting inference did not prevent the original streaks.

## How one stuck child could consume a slot indefinitely

At the time of inspection, each of the four inference children used one CPU
core. The socket counters on each connection showed 2,861 bytes in 132 data
segments. The greeting, staging request and 130 four-tile progress reports
through 520/520 account for that byte count exactly. Last-send times place
two stalls on December 6, another around 15:12 on December 26 and the last
on DSCF4938. Two children had accumulated over 19 CPU days each.

The final tile report precedes the last asynchronous transfer wait, blend
normalization and smooth-region correction. DSCF4938 had no RGB file yet.
There was no stack dump to identify the exact blocking call. The kernel
logged NVIDIA allocation failures at 17:14:39–40, before DSCF4938 staged
its input, with no corresponding errors around the other three stalls or
the successful retry. The evidence does not establish an allocation failure
as the common trigger.

Each service thread waited indefinitely on its inference future. A client
disconnect after the last tile could go undetected until the final reply.
Outstanding futures kept the memory reservations, occupied all four threads
and prevented the five-minute idle shutdown. The service could still greet
incoming clients while no thread could ask them to stage input.

## Recovery

Runtime 1.6.1 uses a native `faulthandler` watchdog in each GB10 inference
child. Tile and output-strip progress refresh the timer. The last tile
starts a fresh five-minute interval. Expiry appends a Python traceback to
`stalls.log` in the versioned cache and exits that child, even if a native
call holds the interpreter lock. The parent retires that pool, releases its
reservation and allows one retry for a connected client. The retry reuses
the staged input and overwrites any partial RGB. A second failure reaches
the client. Staging and readback waits are bounded separately.

Tests blocked a spawned child in a native call after the 520/520 report,
with a shortened timeout. They verified the saved stack, successful retry
in another process, no retry after disconnect, bounded failure on repeated
stalls and release of the reservation. Additional tests checked progress
across several timer intervals, reuse after idle time, healthy sibling
survival and timeouts at both client handoffs.

The first full-size Quality request observed after installation reached
the same 2,861-byte milestone. About 20 seconds later the service sent the
completion reply, the client published a 1,343,774,048-byte checksummed
RGB cache entry and the child went idle. This normal delay is one reason
to allow ample time after the last tile.
