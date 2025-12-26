## Bayesian Network for Course Outcomes

This mini assignment models how study habits propagate through a term using a discrete Bayesian Network implemented with `pgmpy`. The network captures six factors `Attendance`, `StudyHours`, `AssignmentScore`, `PriorKnowledge`, `StressLevel`, and `ExamScore`and ends with the binary `CourseResult` node (Pass/Fail). Variable Elimination inference lets you ask questions such as “What is the probability of failing if attendance and study time are both low and stress is high?”

### Project Structure
- [assignment.py](assignment.py): Defines the network structure, conditional probability tables (CPDs), validates the model, and runs a sample inference query.
- README.md

### Dependencies
- Python ≥ 3.9
- `pgmpy`

Install requirements:
```bash
pip install pgmpy
```

### Running the Example
Execute the script from the project root:
```bash
python assignment.py
```

You should see output similar to:
```
Inference Result:
+--------------------+---------------------+
| CourseResult       |   phi(CourseResult) |
+====================+=====================+
| CourseResult(Pass) |              0.4847 |
+--------------------+---------------------+
| CourseResult(Fail) |              0.5153 |
+--------------------+---------------------+
```
These probabilities correspond to the default evidence (`Attendance=Low`, `StudyHours=Low`, `StressLevel=High`) configured in `inference.query()`; modifying the evidence will change the distribution.

### Network Details
- **Structure**: `Attendance` and `StudyHours` feed `AssignmentScore`; `AssignmentScore`, `PriorKnowledge`, and `StressLevel` influence `ExamScore`; `ExamScore` determines the final `CourseResult`.
- **States**: Each variable is binary (High/Low, Good/Poor, etc.), making the network manageable while still expressive.
- **CPDs**: Probabilities are encoded via `TabularCPD` objects. Update the tables in [assignment.py](assignment.py) to reflect new domain knowledge.

### Custom Experiments
1. Change the evidence provided to `inference.query()` to simulate different scenarios (e.g., High attendance but High stress).
2. Add new nodes such as `SleepQuality` or `PeerSupport` by extending the edge list and creating corresponding CPDs.
3. Swap `VariableElimination` with other inference algorithms available in `pgmpy` to compare performance.

### Troubleshooting
- If `model.check_model()` raises `Model is invalid`, verify that every node has a CPD and that CPD dimensions align with their evidence.
- `ImportError: No module named pgmpy` → ensure the dependency is installed in the active Python environment.

### References
- [pgmpy Documentation](https://pgmpy.org/)
- Koller & Friedman, *Probabilistic Graphical Models* (for theory background)
