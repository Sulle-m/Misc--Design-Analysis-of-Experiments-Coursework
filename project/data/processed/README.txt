SECOM data set, organized for the project "Factorial and RSM study of a machine-learning
wafer-fault detector" (Design and Analysis of Experimentation, H02V8a, KU Leuven, 2026-27)

SOURCE
  UCI Machine Learning Repository, SECOM data set (McCann and Johnston, 2008), license CC BY 4.0
  (https://creativecommons.org/licenses/by/4.0/), https://doi.org/10.24432/C54305.
  UCI distributes the data as secom.data and secom_labels.data. We received uci-secom.csv, a CSV
  conversion of those two files as distributed on Kaggle (1,567 rows, 592 columns). It is
  included unchanged as secom-original.csv. Its numbers equal the UCI values up to the last
  floating-point digit (for example 1.773 is stored as 1.7730000000000001).

WHAT ONE ROW IS
  One production run of a semiconductor manufacturing process: 590 sensor readings, the
  result of the in-house line test (pass or fail) and the date and time of that test.

FILES
  secom-original.csv      the file as received, unchanged
  secom-clean.csv         all 1,567 runs with clear column names, repaired time stamps and the split
  secom-development.csv   the first 1,260 runs in time (88 fails): used for every experiment
  secom-test.csv          the newest 307 runs (16 fails): used once, for the final test
  data-dictionary.csv     one row per column: meaning, missing readings, distinct values, range
                          (counted over all 1,567 runs; a description only, not used by the model)
  README.txt              this file

COLUMNS OF THE CLEAN FILES (the same in all three)
  run_id                  1 to 1,567: row number in the original file; the rows are in time order
  timestamp               date and time of the line test, YYYY-MM-DD HH:MM:SS (repaired, see below)
  timestamp_changed       1 if the repair changed this stamp, else 0 (see change 3)
  split                   development or test
  fail                    1 = the run failed the line test, 0 = it passed
  sensor_000 to sensor_589
                          sensor readings; the number is the column name in the original file
                          ("0" to "589"). What each sensor measures and its unit are not
                          published. An empty field is a missing reading.

CHANGES MADE (NOTHING ELSE WAS CHANGED)
  1. Column names: Time became timestamp, Pass/Fail became fail, "0" to "589" became
     sensor_000 to sensor_589. The columns run_id, timestamp_changed and split were added.
  2. Label: Pass/Fail -1 (pass) and 1 (fail) became fail = 0 and 1.
  3. Time stamps: the original UCI file writes day/month/year, and the conversion read these as
     month/day/year wherever possible. So for every run with a day of the month of 12 or less,
     day and month were swapped (2008-01-08 is really 1 August 2008). We swapped them back. The
     rule applies to 604 stamps; 582 of them change and have timestamp_changed = 1 (in the
     other 22 the day equals the month, so the stamp stays the same and the flag is 0).
     After the repair all runs lie between 19 July 2008 and 17 October 2008, the
     rows are in time order, and every stamp and label agrees with the original UCI label file.
  4. Split: the runs up to and including 02 October 2008 (run_id 1 to 1,260) are the
     development runs: the first 80% of the runs, rounded up to the end of that production day.
     The runs from 03 October 2008 on (run_id 1,261 to 1,567) are the test runs. Cutting at
     midnight keeps every production day on one side of the split.
  5. Layout: fail now comes before the sensors (columns in the order listed above), and the
     lines end in LF instead of the CRLF of the original file.
  The sensor values are untouched: nothing was filled in, rounded or removed, and no sensor
  was dropped.

WHY THE SENSORS WERE NOT CLEANED HERE
  Over all 1,567 runs, 116 sensors are constant (one value whenever they were recorded)
  and 28 more are missing in more than half of the runs; 4.5% of all readings are
  missing. These sensors stay in the files on purpose. The model drops such sensors and fills
  in missing readings inside every training fold, using the training runs only, so that
  nothing about the runs it is validated or tested on leaks into it. On the development runs
  alone, 122 sensors are constant and 24 more are mostly missing, which leaves 444 usable
  sensors (not constant and missing in at most half of the runs); inside a training fold the
  number can differ slightly.

COUNTS
  part          runs   fails   fail share   first run          last run
  development   1260      88        7.0%   2008-07-19 11:55:00   2008-10-02 23:32:00
  test           307      16        5.2%   2008-10-03 00:24:00   2008-10-17 06:07:00
  all           1567     104        6.6%   2008-07-19 11:55:00   2008-10-17 06:07:00

HOW TO CITE
  McCann, M., and Johnston, A. (2008). SECOM [Data set]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C54305
