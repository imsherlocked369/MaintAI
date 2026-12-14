"""Deterministic offline contract/lifecycle tests; no agents or evaluations run."""

from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict
from datetime import datetime
import json
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from orchestration import Actor, ApprovalStatus, ContractError, SharedMemory, TaskStatus
from orchestration.contracts import ASSESSMENT_SAFETY, RESTRICTIONS, SECTION_TOOLS
from orchestration.state import PayloadReference

TIME = "2015-12-15 14:00:00"
PRIVATE = "PRIVATE_SENTINEL_MUST_NOT_BE_SHARED"


def result_for(context, configuration="A_full"):
    ctx = asdict(context)
    configs = {"A_full":["A_full","B_no_errors","C_sensors_only"],
               "B_no_errors":["B_no_errors","C_sensors_only"],
               "C_sensors_only":["C_sensors_only"], None:[]}[configuration]
    blocked = configuration is None
    quality = {"status":"assessed","evidence_ids":["E001"],
               "data_quality_status":{None:"prediction_blocked","A_full":"complete","B_no_errors":"degraded","C_sensors_only":"screening_only"}[configuration],
               "prediction_allowed":not blocked,"eligible_configurations":configs,
               "recommended_configuration":configuration,"screening_only":configuration=="C_sensors_only",
               "source_checks":{k:{"available_in_scenario":v,"usable":v,"status":"valid" if v else "unavailable","message":PRIVATE} for k,v in ctx['source_availability'].items()},
               "limitations":[PRIVATE]}
    prediction = {"status":"not_assessed","evidence_ids":[],"reason":PRIVATE}
    index = [{"evidence_id":"E001","tool":"validate_sensor_data","iteration":1,"status":"success","arguments":{"prompt":PRIVATE}}]
    if not blocked:
        prediction = {"status":"assessed","evidence_ids":["E002"],"configuration":configuration,
                      "prediction_horizon_hours":24,"score_type":"uncalibrated_random_forest_score",
                      "component_results":{c:{"risk_score":0.9 if c=="comp3" else 0.1,"decision_threshold":0.5,
                                                "threshold_exceeded":c=="comp3","decision":"investigation_recommended" if c=="comp3" else "below_threshold"}
                                           for c in ('comp1','comp2','comp3','comp4')},
                      "flagged_components":["comp3"],"investigation_recommended":True,
                      "screening_only":configuration=="C_sensors_only","limitations":[PRIVATE]}
        index.append({"evidence_id":"E002","tool":"predict_failure","iteration":2,"status":"success","arguments":{"prompt":PRIVATE}})
    report = {"agent":"DiagnosticAgent","report_version":"1.0","investigation_status":"completed",
              "report_validation_status":"structured_facts_validated",**ctx,"data_quality":quality,"prediction":prediction,
              "assessment":{"outcome":"prediction_blocked" if blocked else "screening_only" if configuration=='C_sensors_only' else "model_generated_failure_flags",
                            "flagged_components":None if blocked else ['comp3'],**ASSESSMENT_SAFETY,"limitations":[PRIVATE]},
              "operational_restrictions":dict(RESTRICTIONS),"evidence_index":index,
              "llm_interpretation":{"text":PRIVATE},"future_failure_labels":PRIVATE,"metrics":{"private":PRIVATE}}
    for name in SECTION_TOOLS:
        if name not in report:report[name]={"status":"not_assessed","evidence_ids":[],"reason":PRIVATE}
    validation={"validator_version":"1.0","status":"valid","structured_facts_validated":True,
                "llm_interpretation_validated":False,"total_checks":5,"passed_checks":5,"failed_checks":0,"checks":[PRIVATE]}
    return {"agent":"DiagnosticAgent","status":"completed","report_validation_status":"structured_facts_validated",**ctx,
            "diagnostic_report":PRIVATE,"investigation_request":PRIVATE,"evidence":[PRIVATE],"execution_history":[PRIVATE],
            "supervisor_handoff":{"status":"ready","machine_id":ctx['machine_id'],"simulation_time":ctx['simulation_time'],
                                  "human_approval_required":True,"validation":validation,"trusted_report":report}}


def setup(configuration="A_full"):
    memory=SharedMemory()
    availability={"errors":False} if configuration=='B_no_errors' else {"errors":False,"maintenance":False,"metadata":False} if configuration=='C_sensors_only' else {"telemetry":False} if configuration is None else None
    iid=memory.create_investigation(11,TIME,availability)
    task=memory.start_diagnostic_task(iid)
    result=result_for(memory.get_snapshot(iid).context,configuration)
    return memory,iid,task,result


def accept(configuration="A_full"):
    memory,iid,task,result=setup(configuration)
    memory.record_diagnostic_result(iid,task,result)
    return memory,iid,task


def plan_for(memory,iid):
    view=memory.maintenance_input(iid)
    ref=view['validated_findings']['evidence_index'][-1]['evidence_ref']
    return {"actions":[{"action_id":"A001","component":"comp3","action":"inspect","priority":"high","evidence_refs":[ref]}]}


def proposed():
    memory,iid,_=accept()
    task=memory.start_maintenance_task(iid)
    revision=memory.record_maintenance_plan(iid,task,plan_for(memory,iid))
    return memory,iid,task,revision


def reject(memory,iid,call,exception=ContractError):
    before=memory.export_snapshot(iid)
    with pytest.raises(exception):call()
    assert memory.export_snapshot(iid)==before


def test_creation_unique_ids_and_clock_separation():
    m=SharedMemory();a=m.create_investigation(11,'2015-12-15T14:00:00');b=m.create_investigation(11,TIME)
    assert a!=b and str(UUID(a))==a
    s=m.get_snapshot(a)
    assert s.context.simulation_time==TIME and s.revision==0
    assert datetime.fromisoformat(s.created_at).utcoffset().total_seconds()==0
    assert s.events[0].investigation_id==a and s.events[0].state_revision==0
    assert asdict(s.operational_restrictions)==RESTRICTIONS


@pytest.mark.parametrize('machine',[0,-1,True,False,'11',1.5,None])
def test_invalid_machine_ids(machine):
    with pytest.raises(ContractError):SharedMemory().create_investigation(machine,TIME)


@pytest.mark.parametrize('timestamp',['bad','2015-12-15 14:30:00','2015-12-15T14:00:00+00:00','2015-12-15 14:00:00.000000001',None,False,0])
def test_invalid_timestamps(timestamp):
    with pytest.raises(ContractError):SharedMemory().create_investigation(11,timestamp)


@pytest.mark.parametrize('availability',[{'unknown':True},{'errors':'false'},{'errors':0},{'errors':None},[]])
def test_invalid_availability(availability):
    with pytest.raises(ContractError):SharedMemory().create_investigation(11,TIME,availability)


def test_partial_availability_and_context_immutability():
    m=SharedMemory();value={'errors':False};i=m.create_investigation(11,TIME,value);value['errors']=True
    s=m.get_snapshot(i)
    assert asdict(s.context.source_availability)=={'telemetry':True,'errors':False,'maintenance':True,'metadata':True}
    with pytest.raises(FrozenInstanceError):s.context.machine_id=99
    with pytest.raises(FrozenInstanceError):s.context.source_availability.errors=True


def test_isolation_and_defensive_snapshots():
    m,i,task,r=setup();other=m.create_investigation(12,TIME);m.record_diagnostic_result(i,task,r)
    snap=m.get_snapshot(i);snap.diagnostic.validated_findings['prediction']['flagged_components'].clear();snap.events.clear()
    exported=m.export_snapshot(i);exported['context']['machine_id']=99
    view=m.maintenance_input(i);view['validated_findings'].clear()
    assert m.get_snapshot(i).diagnostic.validated_findings['prediction']['flagged_components']==['comp3']
    assert m.get_snapshot(i).events and m.get_snapshot(i).context.machine_id==11
    assert m.get_snapshot(other).revision==0


def test_acceptance_preserves_only_safe_facts():
    m,i,t,r=setup();private_ref=str(uuid4());m.record_diagnostic_result(i,t,r,private_ref)
    r.clear()
    snap=m.get_snapshot(i);view=m.maintenance_input(i)
    assert snap.diagnostic.task_status==TaskStatus.FINISHED
    assert snap.diagnostic.result_status=='completed' and snap.diagnostic.handoff_status=='ready'
    assert snap.diagnostic.validation_summary.structured_facts_validated is True
    assert PRIVATE not in json.dumps(m.export_snapshot(i))
    assert private_ref not in json.dumps(view)
    assert 'arguments' not in json.dumps(view) and 'execution_history' not in json.dumps(view)
    assert 'future_failure_labels' not in json.dumps(view)
    assert view['validated_findings']['prediction']['score_type']=='uncalibrated_random_forest_score'


@pytest.mark.parametrize('path,value',[
    (('agent',),'MaintenanceAgent'),
    (('supervisor_handoff','trusted_report','agent'),'MaintenanceAgent'),
    (('status',),'incomplete'),(('report_validation_status',),'invalid'),
    (('supervisor_handoff','status'),'blocked'),
    (('supervisor_handoff','validation','status'),'invalid'),
    (('supervisor_handoff','validation','structured_facts_validated'),1),
    (('supervisor_handoff','validation','llm_interpretation_validated'),True),
    (('supervisor_handoff','validation','failed_checks'),1),
    (('supervisor_handoff','validation','total_checks'),0),
    (('supervisor_handoff','trusted_report'),None),
    (('supervisor_handoff','trusted_report','report_validation_status'),'not_validated'),
    (('supervisor_handoff','human_approval_required'),False),
    (('supervisor_handoff','trusted_report','operational_restrictions','automatic_machine_control'),True),
    (('supervisor_handoff','trusted_report','operational_restrictions','automatic_maintenance_authorization'),True),
    (('supervisor_handoff','trusted_report','operational_restrictions','decision_support_only'),False),
    (('supervisor_handoff','trusted_report','operational_restrictions','human_approval_required'),False),
    (('supervisor_handoff','trusted_report','assessment','physical_failure_confirmed'),True),
    (('supervisor_handoff','trusted_report','assessment','machine_safety_established'),True),
    (('supervisor_handoff','trusted_report','assessment','maintenance_action_authorized'),True),
    (('supervisor_handoff','trusted_report','assessment','human_approval_required'),False),
])
def test_unsafe_or_invalid_handoffs_are_atomic(path,value):
    m,i,t,r=setup();obj=r
    for key in path[:-1]:obj=obj[key]
    obj[path[-1]]=value
    reject(m,i,lambda:m.record_diagnostic_result(i,t,r))


@pytest.mark.parametrize('layer',['result','handoff','report'])
@pytest.mark.parametrize('field,value',[('machine_id',12),('simulation_time','2015-12-15 15:00:00')])
def test_context_mismatch(layer,field,value):
    m,i,t,r=setup();obj=r if layer=='result' else r['supervisor_handoff'] if layer=='handoff' else r['supervisor_handoff']['trusted_report']
    obj[field]=value
    reject(m,i,lambda:m.record_diagnostic_result(i,t,r))


def test_availability_mismatch_and_missing_fields():
    m,i,t,r=setup();r['supervisor_handoff']['trusted_report']['source_availability']['errors']=False
    reject(m,i,lambda:m.record_diagnostic_result(i,t,r))
    for missing in ('supervisor_handoff','status','machine_id','simulation_time','source_availability'):
        broken=result_for(m.get_snapshot(i).context);broken.pop(missing)
        reject(m,i,lambda:m.record_diagnostic_result(i,t,broken))
    reject(m,i,lambda:m.record_diagnostic_result(i,t,{'status':'completed','supervisor_handoff':{'status':'blocked','trusted_report':None}}))


def test_eligible_configuration_must_have_usable_sources():
    m,i,t,r=setup()
    r['supervisor_handoff']['trusted_report']['data_quality']['source_checks']['telemetry']['usable']=False
    reject(m,i,lambda:m.record_diagnostic_result(i,t,r))


def test_quality_coverage_is_nested_allowlist_and_finite():
    m,i,t,r=setup()
    telemetry=r['supervisor_handoff']['trusted_report']['data_quality']['source_checks']['telemetry']
    telemetry['coverage']={'expected_observations':48,'available_observations':48,'missing_observations':0,
                           'unexpected_observations':0,'coverage_percentage':float('nan'),'complete_window':True,'message':PRIVATE}
    reject(m,i,lambda:m.record_diagnostic_result(i,t,r))
    telemetry['coverage']['coverage_percentage']=100.0
    m.record_diagnostic_result(i,t,r)
    projected=m.maintenance_input(i)['validated_findings']['data_quality']['source_checks']['telemetry']['coverage']
    assert projected['coverage_percentage']==100.0 and 'message' not in projected


def test_private_result_reference_is_opaque_uuid_only():
    m,i,t,r=setup()
    reject(m,i,lambda:m.record_diagnostic_result(i,t,r,'private/result.json'))
    reject(m,i,lambda:m.record_diagnostic_result(i,t,r,PRIVATE))


@pytest.mark.parametrize('score',[True,float('nan'),float('inf'),-0.1,1.1,'0.9'])
def test_malformed_nested_scores(score):
    m,i,t,r=setup();r['supervisor_handoff']['trusted_report']['prediction']['component_results']['comp3']['risk_score']=score
    reject(m,i,lambda:m.record_diagnostic_result(i,t,r))


def test_duplicate_and_invalid_evidence_references():
    m,i,t,r=setup();report=r['supervisor_handoff']['trusted_report']
    report['evidence_index'].append(deepcopy(report['evidence_index'][0]))
    reject(m,i,lambda:m.record_diagnostic_result(i,t,r))
    r=result_for(m.get_snapshot(i).context);r['supervisor_handoff']['trusted_report']['prediction']['evidence_ids']=['E999']
    reject(m,i,lambda:m.record_diagnostic_result(i,t,r))


def test_qualified_refs_and_reused_local_evidence_ids():
    m,i,t=accept();ref=m.maintenance_input(i)['validated_findings']['prediction']['evidence_refs'][0]
    assert ref=={'investigation_id':i,'diagnostic_task_id':t,'evidence_id':'E002'}
    t2=m.start_diagnostic_task(i);m.record_diagnostic_result(i,t2,result_for(m.get_snapshot(i).context))
    assert t2!=t
    assert m.maintenance_input(i)['validated_findings']['prediction']['evidence_refs'][0]['diagnostic_task_id']==t2


@pytest.mark.parametrize('configuration',['B_no_errors','C_sensors_only',None])
def test_degraded_screening_and_prediction_blocked(configuration):
    m,i,_=accept(configuration);f=m.maintenance_input(i)['validated_findings']
    assert f['data_quality']['recommended_configuration']==configuration
    assert f['operational_restrictions']==RESTRICTIONS
    if configuration is None:
        assert f['prediction']['status']=='not_assessed' and f['assessment']['outcome']=='prediction_blocked'
    if configuration=='C_sensors_only':
        assert f['prediction']['screening_only'] is True
        reject(m,i,lambda:m.finalize_investigation(i,'no_action'))


def test_diagnostic_invocation_failure_and_retry_stale_result():
    m,i,t,r=setup();m.record_diagnostic_failure(i,t,TimeoutError(PRIVATE))
    snap=m.get_snapshot(i);assert snap.diagnostic.task_status==TaskStatus.FAILED
    assert snap.diagnostic.result_status is None and snap.diagnostic.error.exception_type=='TimeoutError'
    assert PRIVATE not in json.dumps(m.export_snapshot(i))
    reject(m,i,lambda:m.maintenance_input(i))
    t2=m.start_diagnostic_task(i);reject(m,i,lambda:m.record_diagnostic_result(i,t,r))
    m.record_diagnostic_result(i,t2,r)


def test_invalid_transitions_leave_state_unchanged():
    m,i,t,r=setup()
    reject(m,i,lambda:m.start_diagnostic_task(i))
    reject(m,i,lambda:m.start_maintenance_task(i))
    reject(m,i,lambda:m.finalize_investigation(i,'blocked'))
    m.record_diagnostic_result(i,t,r)
    reject(m,i,lambda:m.record_diagnostic_result(i,t,r))
    reject(m,i,lambda:m.record_diagnostic_failure(i,t,ValueError()))


def test_maintenance_failure_and_stale_task():
    m,i,_=accept();t=m.start_maintenance_task(i);m.record_maintenance_failure(i,t,RuntimeError(PRIVATE))
    assert m.get_snapshot(i).maintenance.error.exception_type=='RuntimeError'
    t2=m.start_maintenance_task(i)
    reject(m,i,lambda:m.record_maintenance_plan(i,t,plan_for(m,i)))
    assert t2!=t and PRIVATE not in json.dumps(m.export_snapshot(i))


def test_cross_investigation_result_and_reference_rejected():
    m,i,t,r=setup();other=m.create_investigation(11,TIME);other_task=m.start_diagnostic_task(other)
    reject(m,other,lambda:m.record_diagnostic_result(other,t,r))
    m.record_diagnostic_result(i,t,r)
    m.record_diagnostic_result(other,other_task,result_for(m.get_snapshot(other).context))
    reject(m,other,lambda:m.record_event(other,'supervisor','maintenance','handoff_sent',other_task,
                                       [PayloadReference('diagnostic_findings',t)]))
    mt=m.start_maintenance_task(other);plan=plan_for(m,i)
    reject(m,other,lambda:m.record_maintenance_plan(other,mt,plan))


@pytest.mark.parametrize('field,value',[('approved',True),('diagnostic_report',PRIVATE),('human_approval_required',False)])
def test_plan_cannot_smuggle_narrative_or_approval(field,value):
    m,i,_=accept();t=m.start_maintenance_task(i);p=plan_for(m,i);p[field]=value
    reject(m,i,lambda:m.record_maintenance_plan(i,t,p))


def test_plan_revisions_and_replacement_invalidate_approval():
    m,i,t,rev=proposed();who=str(uuid4());m.request_human_approval(i,rev,['A001'])
    m.record_human_decision(i,rev,['A001'],True,who)
    assert m.get_snapshot(i).human_approval.approved_by==who
    assert m.get_snapshot(i).maintenance.validation_status=='not_validated'
    rev2=m.record_maintenance_plan(i,t,plan_for(m,i))
    assert rev2==rev+1
    approval=m.get_snapshot(i).human_approval
    assert approval.status==ApprovalStatus.INVALIDATED and approval.approved_plan_revision is None
    reject(m,i,lambda:m.request_human_approval(i,rev,['A001']))
    reject(m,i,lambda:m.finalize_investigation(i,'plan_approved'))


def test_plan_input_and_export_are_defensive_copies():
    m,i,_=accept();t=m.start_maintenance_task(i);plan=plan_for(m,i)
    m.record_maintenance_plan(i,t,plan)
    plan['actions'][0]['evidence_refs'].clear()
    exported=m.export_snapshot(i);exported['maintenance']['proposed_plan']['actions'].clear()
    assert m.get_snapshot(i).maintenance.proposed_plan['actions'][0]['evidence_refs']


def test_new_diagnosis_invalidates_plan_approval_and_old_maintenance():
    m,i,t,rev=proposed();m.request_human_approval(i,rev,['A001']);m.record_human_decision(i,rev,['A001'],True,str(uuid4()))
    old_plan=plan_for(m,i);diagnostic=m.start_diagnostic_task(i)
    assert m.get_snapshot(i).human_approval.status==ApprovalStatus.INVALIDATED
    assert m.get_snapshot(i).maintenance.proposed_plan is None
    reject(m,i,lambda:m.record_maintenance_plan(i,t,old_plan))
    m.record_diagnostic_result(i,diagnostic,result_for(m.get_snapshot(i).context))
    task=m.start_maintenance_task(i);new_rev=m.record_maintenance_plan(i,task,plan_for(m,i))
    assert new_rev==rev+1


@pytest.mark.parametrize('scope',[[],['A999'],['A001','A001'],'A001'])
def test_human_approval_scope_validation(scope):
    m,i,_,rev=proposed();reject(m,i,lambda:m.request_human_approval(i,rev,scope))


def test_human_decision_requires_request_revision_scope_and_external_subject():
    m,i,_,rev=proposed();who=str(uuid4())
    reject(m,i,lambda:m.record_human_decision(i,rev,['A001'],True,who))
    m.request_human_approval(i,rev,['A001'])
    reject(m,i,lambda:m.record_human_decision(i,rev+1,['A001'],True,who))
    reject(m,i,lambda:m.record_human_decision(i,rev,['A001'],'yes',who))
    reject(m,i,lambda:m.record_human_decision(i,rev,['A001'],True,'maintenance'))
    reject(m,i,lambda:m.record_supervisor_decision(i,'approve','complete'))
    reject(m,i,lambda:m.record_event(i,'maintenance','human','approval_approved'))
    m.record_human_decision(i,rev,['A001'],False,who)
    assert m.get_snapshot(i).human_approval.status==ApprovalStatus.REJECTED
    assert m.get_snapshot(i).human_approval.approved_at is None
    m.finalize_investigation(i,'plan_rejected')


def test_approval_scope_cannot_widen_at_decision():
    m,i,t,rev=proposed();p=plan_for(m,i);second=deepcopy(p['actions'][0]);second['action_id']='A002';p['actions'].append(second)
    rev=m.record_maintenance_plan(i,t,p);m.request_human_approval(i,rev,['A001'])
    reject(m,i,lambda:m.record_human_decision(i,rev,['A001','A002'],True,str(uuid4())))


def test_event_traceability_monotonic_revisions_and_json():
    m,i,t=accept();start=m.get_snapshot(i).revision
    decision=m.record_supervisor_decision(i,'delegate_maintenance','flagged_component',t)
    event=m.record_event(i,Actor.SUPERVISOR,Actor.MAINTENANCE,'handoff_sent',t,
                         [PayloadReference('supervisor_decision',decision,start+1)])
    s=m.get_snapshot(i)
    assert s.revision==start+2 and s.events[-1].event_id==event
    assert all(e.investigation_id==i for e in s.events)
    assert len({e.event_id for e in s.events})==len(s.events)
    assert [e.state_revision for e in s.events]==sorted(e.state_revision for e in s.events)
    assert json.loads(json.dumps(m.export_snapshot(i),allow_nan=False))==m.export_snapshot(i)
    reject(m,i,lambda:m.record_event(i,'supervisor','maintenance','handoff_sent',str(uuid4())))
    reject(m,i,lambda:m.record_event(i,'supervisor','maintenance','handoff_sent',t,[{'message':PRIVATE}]))


def test_finalization_no_actions_and_closed_state():
    m,i,_,rev=proposed();m.request_human_approval(i,rev,['A001']);m.record_human_decision(i,rev,['A001'],True,str(uuid4()))
    m.finalize_investigation(i,'plan_approved');s=m.get_snapshot(i)
    assert s.outcome.status=='finalized' and s.outcome.summary['actions_executed'] is False
    assert s.outcome.summary['machine_safety_established'] is False
    reject(m,i,lambda:m.start_diagnostic_task(i))
    reject(m,i,lambda:m.record_supervisor_decision(i,'hold','human_review'))


def test_no_flag_outcome_never_claims_machine_safety():
    m,i,t,r=setup();report=r['supervisor_handoff']['trusted_report'];p=report['prediction']
    p['component_results']['comp3'].update(risk_score=0.1,threshold_exceeded=False,decision='below_threshold')
    p.update(flagged_components=[],investigation_recommended=False)
    report['assessment'].update(outcome='no_model_generated_failure_flags',flagged_components=[])
    m.record_diagnostic_result(i,t,r);m.finalize_investigation(i,'no_action')
    assert m.get_snapshot(i).outcome.summary['machine_safety_established'] is False


def test_compatible_with_stored_dev02_all_nested_projection_fields():
    path=Path(__file__).resolve().parents[1]/'diagnostic_agent/results/agent_evaluation/scenario_runs/20261212_193601_190913/DEV02_repeat_01.json'
    raw=path.read_bytes();data=json.loads(raw);result=data['investigation'];m=SharedMemory()
    i=m.create_investigation(result['machine_id'],result['simulation_time'],result['source_availability']);t=m.start_diagnostic_task(i)
    r=deepcopy(result);report=r['supervisor_handoff']['trusted_report']
    report['baseline_comparison']['observations'][0]['comparison']['exception_message']=PRIVATE
    report['evidence_index'][0]['arguments']['unrestricted_message']=PRIVATE
    report['source_availability']['errors']=True
    m.record_diagnostic_result(i,t,r)
    findings=m.maintenance_input(i)['validated_findings']
    assert all(findings[k]['status']=='assessed' for k in SECTION_TOOLS)
    assert PRIVATE not in json.dumps(findings)
    assert 'execution_time_ms' not in json.dumps(findings['baseline_comparison'])
    assert path.read_bytes()==raw
