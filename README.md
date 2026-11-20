# Mathe_frag_mal_Mama

This private repository has the intention to help my two boys to understand better the key concepts of their current curriculum in school.

## Quadratic function intersection app

The Flask app lets you enter two polynomial expressions in `x` (degree 2 or lower), see their graph, and inspect the equation coefficients and real intersection points.

### Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000> in your browser. Use explicit multiplication such as `3*x`; `^` and `**` both work for powers. Only arithmetic with constant divisors and powers 0–2 is supported.

### Run tests

```powershell
python -m unittest discover -s tests
```
