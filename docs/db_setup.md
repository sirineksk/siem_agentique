# Database setup (PostgreSQL)

The project logs its results in a PostgreSQL database named `siem_db`
(technical spec, section 6). The same code also works with SQLite.

## 1. Install PostgreSQL

Install PostgreSQL 15 or later. Keep port `5432` and note the password
of the `postgres` user.

## 2. Create the database `siem_db`

With pgAdmin: right-click **Databases** > **Create** > **Database...**,
type `siem_db`, then **Save**.

Or with the command line:

```
createdb -U postgres siem_db
```

## 3. Fill the `.env` file

Copy `.env.example` to `.env` (in the project root) and replace
`YOUR_PASSWORD` with your real password:

```
DATABASE_URL=postgresql+psycopg://postgres:YOUR_PASSWORD@localhost:5432/siem_db
```

The `.env` file is private and is never pushed to Git.

If PostgreSQL cannot be used, a temporary fallback is:

```
DATABASE_URL=sqlite:///siem.db
```

If the password contains special characters (`@`, `#`, `/`, `:`, `%`),
they must be URL-encoded in `DATABASE_URL`.

## 4. Install the dependencies

With the virtual environment activated:

```
pip install -r requirements.txt
```

## 5. Create the five tables

```
python -m src.database.db --init
```

Expected output (the password is hidden):

```
Database: postgresql+psycopg://postgres:***@localhost:5432/siem_db
Tables: ['analysis_runs', 'datasets', 'detection_results', 'evaluation_metrics', 'response_actions']
```

The command can be run again safely: existing tables are kept.

## 6. Run the database tests

```
pytest tests/test_db.py
```

The tests use a temporary SQLite file, so PostgreSQL is not needed.

## Common errors

| Message | Cause |
|---|---|
| `password authentication failed` | Wrong password in `.env` |
| `connection refused` | PostgreSQL is not running, or the port is not 5432 |
| `database "siem_db" does not exist` | Step 2 was skipped: create the database |
| `DATABASE_URL is not set` | The `.env` file is missing or misnamed |