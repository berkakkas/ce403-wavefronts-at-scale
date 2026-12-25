# Live defense guide

Use a small case for the demo. Practice explaining the answers and changing the code before the assessment.

## Three-minute demo

1. Load `env.ps1` in PowerShell as shown in the README. Run `.\bin\cpu.exe seq 10 10 0`. The published result is score 4, row 3, column 5 and checksum 53.
2. Run `.\bin\cpu.exe tiled 67 95 5 32`, then `mpiexec -n 3 bin\dist.exe hybrid 67 95 5 32 19` and `.\bin\gpu.exe optimized 67 95 5 32`. Point out the short last tile and short last row block. Compare the first four fields.
3. Change T from 32 to 16. Predict the same four fields and more tile waves. Confirm it. Use the larger timings from the repository for speed comparisons because tiny cases mostly show overhead.

## Be ready to draw the dependencies

- Draw the north, west and northwest arrows into (i,j). The first two lower i+j by one, the last by two. That proves why the barrier is needed and why three buffers suffice.
- In `cpu.hpp` trace the top and west boundaries of a tile. The northeast input must survive as the northwest input of the tile to its right. Saving it after overwriting the top border silently corrupts the next wave.
- In `dist.cpp` show how the first M % P ranks get an extra column. An empty rank still calls all reductions. If a block is h rows tall it sends h+1 scores. Draw the top corner and the last column for a two-row example.
- A lower rank may hold a later row. For equal scores at (5,1) and (2,9), the second one wins regardless of rank. Explain why reducing score first and then the smallest row-major offset always works. A 32-bit index cannot encode ten billion positions.
- In `gpu.cu` trace block index zero through two consecutive launches. A stream orders the launches. Each block owns its slot for one launch. The final kernel reduces slots into one result. Blocks in one launch cannot rely on a block-local barrier for communication with each other.
- The score fits in int. The checksum is unsigned so wraparound is defined. Initialization to score −1 makes an all-zero interior choose (1,1).

## Predict a live change before running it

| Requested change | Prediction and code to inspect |
|---|---|
| Double B | Roughly half as many boundary messages but twice as much work per pipeline stage. Look at the optimum in logs/model.json and the measured curve. |
| Report the last tied cell | Reverse the equal-score comparison in Result::consider, update the strict row scan, and switch the global position reduction to maximum with an appropriate losing sentinel. Update the oracle too. |
| Add a northeast dependency | (i−1,j+1) has the same old wave index. With 2i+j the four predecessors have offsets 1, 2, 3 and 1. The rolling buffers, right halo and inter-tile dependencies must be redesigned. |
| Transpose a rectangular input | Preserve the original sequence stream IDs when swapping roles and map positions back before tie-breaking. Exchanging N and M alone generates different sequences. |

## Explain the measurements

Use the measured sequential time for the same dimensions as each comparison. Explain the two ping-pong regressions and why a negative fitted latency is unphysical. Derive T from the fill time plus K−1 increments. Explain why the optimum of a continuous model may fall between actual block sizes. Show the CPU tile sweep, the hybrid comparison and a row of the Nsight CSV. A kernel interval includes active execution and gaps. Kernel timestamps alone cannot establish cache misses, bandwidth saturation or achieved occupancy.

The appendix describes Codex assistance. Verify it against your own use of tools and be ready to explain every submitted line.
