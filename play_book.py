import yaml
import json
import time
from datetime import datetime

try:
    with open(r'./artifacts/playbook.yaml', 'r', encoding='utf8') as file:
        configuration_data = yaml.safe_load(file)
except FileNotFoundError:
    print(f"Error: The file './artifacts/playbook.yaml' was not found.")
except yaml.YAMLError as exc:
    print(f"Error parsing YAML file: {exc}")


check = dict()
for hypothesis_id in configuration_data["checks"]:
    check[hypothesis_id["hypothesis_id"]] = hypothesis_id
default = dict()
for defaults in configuration_data["global_defaults"]:
    default[defaults] = configuration_data["global_defaults"][defaults]

def decisionHelper(label, hypothesis):
    """
    Return Severity and Action
    If the label is overriden in the hypothesis then it is returned
    Else the global defaults are set
    """
    if "overrides" in hypothesis:
        print(hypothesis["hypothesis_id"],label in hypothesis["overrides"].keys())
        if label in hypothesis["overrides"].keys():
            severity = hypothesis["overrides"][label]["severity"]
            action = hypothesis["overrides"][label]["action"]
            print("true",severity,action)
            return severity,action
    severity = default["label_to_default_decision"][label]["severity"]
    action = default["label_to_default_decision"][label]["action"]
    return severity,action

def formatObjectToHypothesis(object):
    '''
    Converts Annotation to list of hypotheses
    '''
    predictionArray = []
    for i in range(0,len(object)):
        match object[i][0]:
            case 'nda-11':
                hypothesis_id = "H09"
            case 'nda-16':
                hypothesis_id = "H13"
            case 'nda-15':
                hypothesis_id = "H12"
            case 'nda-10':
                hypothesis_id = "H08"
            case 'nda-2':
                hypothesis_id = "H02"
            case 'nda-1':
                hypothesis_id = "H01"
            case 'nda-19':
                hypothesis_id = "H16"
            case 'nda-12':
                hypothesis_id = "H10"
            case 'nda-20':
                hypothesis_id = "H17"
            case 'nda-3':
                hypothesis_id = "H03"
            case 'nda-18':
                hypothesis_id = "H15"
            case 'nda-7':
                hypothesis_id = "H06"
            case 'nda-17':
                hypothesis_id = "H14"
            case 'nda-8':
                hypothesis_id = "H07"
            case 'nda-13':
                hypothesis_id = "H11"
            case 'nda-5':
                hypothesis_id = "H05"
            case 'nda-4':
                hypothesis_id = "H04"
        label = object[i][1]["choice"]
        evidence = object[i][1]["spans"]
        prediction = {"hypothesis_id":hypothesis_id, "predicted_label":label,"supporting_evidence":evidence}
        predictionArray.append(prediction)
    return predictionArray;

def apply(prediction):
    '''
    Converts hypothesis to playbook
    '''
    start_time = datetime.now().isoformat()
    hypothesis = check[prediction["hypothesis_id"]];
    status = default["label_to_status"][prediction["predicted_label"]]
    severity,action = decisionHelper(prediction["predicted_label"], hypothesis)
    evidence = prediction["supporting_evidence"]
    title = hypothesis["title"] + ":"
    rationale_template = hypothesis['rationale_templates'][status]
    rationale_template = rationale_template.replace("{HYPOTHESIS_TITLE}:", title)
    rationale_template = rationale_template.replace("{SEVERITY};", severity + ";")
    rationale_template = rationale_template.replace("{ACTION}.", action+".")
    end_time = datetime.now().isoformat()
    playbook = {
    "hypothesis_id" : prediction["hypothesis_id"],
    "status" : status,
    "label" : prediction["predicted_label"],
    "criticality" : hypothesis["criticality"],
    "title" : title,
    "severity" : severity, # Convert to enums if needed
    "action" : action, # Convert to enums if needed
    "rationale" : rationale_template,
    "start_time" : start_time,
    "end_time" : end_time,
    "evidence" : evidence
    }
    return playbook

def applyOnObject(predictionArray) :
    result = []
    for p in predictionArray:
        playbook = apply(p)
        result.append(playbook)
    return result

def finalOutput(objectArray):
    result = []
    for object in objectArray:
        predictionArray = formatObjectToHypothesis(list(object["annotations"].items()))
        temp = applyOnObject(predictionArray);
        result.append(temp)
    return result

# Change path to the json that is holding the output.
# OR make data = dictionary instead.

try:
    with open(r'./artifacts/outputExample.json', 'r',encoding='utf-8') as file:
        data = json.load(file)
    x = finalOutput(data)
    print(x)
except FileNotFoundError:
    pass







'''
check = dict()
for hypothesis_id in configuration_data["checks"]:
    check[hypothesis_id["hypothesis_id"]] = hypothesis_id

c = "H17"
s = "ENTAILED"
severity = "LOW"
action = "ESCALATE"

if c in check:
    print(check[c])

default = dict()
for defaults in configuration_data["global_defaults"]:
    default[defaults] = configuration_data["global_defaults"][defaults]
'''
