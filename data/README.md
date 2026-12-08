# data/

Nothing here is committed. `python run_all.py` creates:

- `raw/LendingClubData_<year>.rda`: the 8 yearly LendingClub files (2007–2014, 59 MB), downloaded from
  `github.com/kuhnrl30/LendingClubData` at commit `b9203b8` and checked against the SHA-256 hashes in
  `src/lendingai/config.py`.
- `processed/loans.csv.gz`: the 285,406-loan study cohort (36-month loans, Jun-2007 to Sep-2014, final
  status known) with the columns the project uses.
- `processed/cohort_log.json`: how many loans each cohort rule kept.

To rebuild from scratch, delete this folder's `raw/` and `processed/` and run `python run_all.py` again.
