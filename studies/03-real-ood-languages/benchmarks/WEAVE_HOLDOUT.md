# PotetoWeave follow-up design

Written before starting the medium-effort batch. The low-effort pilot suggested
that supplying every switch boundary would improve routing accuracy over
supplying every second boundary.

* Use all 12 next seeds 62952 through 62963 (trace13 through trace24), six
  stages on 32 lanes, with the same stride and mask generator.
* Run gpt-6.3-astra at medium effort once per condition per seed. Cap each
  call at 180 seconds. Dispatch the two conditions adjacently, alternating
  which goes first. No feedback or retries of completed responses.
* Both prompts ask only for the final permutation. Both give optional vectors
  after stages 2 and 4. The full prompt adds the rows for stages 1, 3 and 5.
  Use identical mask syntax and identical final-output checking in both.
* Primary outcome is exact program success within time. Use a two-sided
  exact paired McNemar test, also report the completed-pair table and include
  the test in the correction across all reported accuracy comparisons.
  Do not pool this sample with the exploratory low-effort data.
* This is a local design record, without external registration or timestamping.
