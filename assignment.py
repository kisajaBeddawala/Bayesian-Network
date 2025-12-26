from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# Define the Bayesian Network structure
model = DiscreteBayesianNetwork([
    ('Attendance', 'AssignmentScore'),
    ('StudyHours', 'AssignmentScore'),
    ('AssignmentScore', 'ExamScore'),
    ('PriorKnowledge', 'ExamScore'),
    ('StressLevel', 'ExamScore'),
    ('ExamScore', 'CourseResult')
])

# Define CPD for Attendance
attendance = TabularCPD(
    variable='Attendance',
    variable_card=2,
    values=[[0.6], [0.4]],
    state_names={'Attendance': ['High', 'Low']}
)

# Define CPD for StudyHours
study_hours = TabularCPD(
    variable='StudyHours',
    variable_card=2,
    values=[[0.5], [0.5]],
    state_names={'StudyHours': ['High', 'Low']}
)

# Define CPD for PriorKnowledge
prior_knowledge = TabularCPD(
    variable='PriorKnowledge',
    variable_card=2,
    values=[[0.55], [0.45]],
    state_names={'PriorKnowledge': ['Good', 'Poor']}
)

# Define CPD for StressLevel
stress_level = TabularCPD(
    variable='StressLevel',
    variable_card=2,
    values=[[0.6], [0.4]],
    state_names={'StressLevel': ['Low', 'High']}
)

# Define CPD for AssignmentScore
assignment_score = TabularCPD(
    variable='AssignmentScore',
    variable_card=2,
    values=[
        [0.9, 0.7, 0.6, 0.3],  # Good
        [0.1, 0.3, 0.4, 0.7]   # Poor
    ],
    evidence=['Attendance', 'StudyHours'],
    evidence_card=[2, 2],
    state_names={
        'AssignmentScore': ['Good', 'Poor'],
        'Attendance': ['High', 'Low'],
        'StudyHours': ['High', 'Low']
    }
)

# Define CPD for ExamScore
exam_score = TabularCPD(
    variable='ExamScore',
    variable_card=2,
    values=[
        [0.95, 0.85, 0.75, 0.60, 0.65, 0.40, 0.30, 0.10],  # Good
        [0.05, 0.15, 0.25, 0.40, 0.35, 0.60, 0.70, 0.90]   # Poor
    ],
    evidence=['AssignmentScore', 'PriorKnowledge', 'StressLevel'],
    evidence_card=[2, 2, 2],
    state_names={
        'ExamScore': ['Good', 'Poor'],
        'AssignmentScore': ['Good', 'Poor'],
        'PriorKnowledge': ['Good', 'Poor'],
        'StressLevel': ['Low', 'High']
    }
)


# Define CPD for CourseResult
course_result = TabularCPD(
    variable='CourseResult',
    variable_card=2,
    values=[
        [0.9, 0.2],  # Pass
        [0.1, 0.8]   # Fail
    ],
    evidence=['ExamScore'],
    evidence_card=[2],
    state_names={
        'CourseResult': ['Pass', 'Fail'],
        'ExamScore': ['Good', 'Poor']
    }
)


# Add CPDs to the model
model.add_cpds(
    attendance,
    study_hours,
    prior_knowledge,
    stress_level,
    assignment_score,
    exam_score,
    course_result)

# Validate the model
assert model.check_model(), "Model is invalid"

# Perform inference
inference = VariableElimination(model)

query_result = inference.query(
    variables=['CourseResult'],
    evidence={
        'Attendance': 'Low',
        'StudyHours': 'Low',
        'StressLevel': 'High',
    }
)

print("Inference Result:")
print(query_result)