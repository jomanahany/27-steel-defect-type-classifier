**Observations.**
- The production setting (conveyor length × plate thickness × steel type) gives 218 groups in train. 61 are singletons and the largest has 108 rows.
- Classes spread across settings very differently. **Stains comes from only 5 settings, with 52 % in one.** Z_Scratch and K_Scatch each come from 14–15 settings, while Pastry, Bumps and Other_Faults are spread over 59–158 settings.
- Y-position adjacency adds little within a setting: a defect's Y-neighbour has the same class 71.5 % of the time, against 66.4 % expected if the order were random.

**Interpretation.** Production setting is the only usable proxy for plate or batch. Finer groups built from Y gaps do not form clearly purer units and would be arbitrary, so they are not used. The setting is coarser than a plate (one setting covers many plates), so grouping by it gives a *pessimistic* estimate: the model is asked to handle settings it has never seen. A random-row split gives an *optimistic* estimate when plates recur. The two schemes together bracket the realistic performance.
