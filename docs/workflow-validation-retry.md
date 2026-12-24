# Validation retries with a candidate output

`reject_upstream` can reject only the immediately preceding completed node in
the current execution sequence. It cannot select a remote node or cross a
gateway/branch boundary. Legacy Script `target_node_id` hints are accepted only
when they equal that unique predecessor; Agent tools expose no target argument.

For an Agent predecessor with its original Session available,
`output_repair_max_count` controls how many downstream feedback turns that
formal Node attempt can append to the same Session (default 1, 0 disables).
The count is a non-negative integer. A feedback turn retains the attempt number,
frozen input and Session; a new formal attempt resets this repair count.
Rejected variables and files are retracted before feedback is sent. Every new
output runs through the existing Agent output gates before publication and
the downstream validator checks it again. Once the budget is exhausted, or no
Agent Session exists, the current attempt fails and the existing
`auto_retry_count`/skip/stop policy applies. Automatic retries use a new Session.

Built-in Core JSON validation failures directly fail the Node attempt, including
invalid JSON from a feedback turn with repair budget remaining. Other Core gates
retain their existing failure behavior. Only downstream `reject_upstream`
enters same-Session repair; this is not network interruption recovery.

Each repair is bound to a new native turn. The old invocation drains before
callbacks are rebound, the consumed turn is acknowledged, and the new workflow
recipient carries `output_repair_count` to prevent old result replay. Legacy
recipients without the field mean round 0. Cancellation stops the repair before
the validator can continue; late completion callbacks cannot publish outputs.

An Agent may opt into `node_params.retry_with_output=true`. Other nodes retain
their existing retry behavior. This is retry context, not an additional model
call or an independent repair budget.

For a built-in output gate failure, the Agent result carries the rejected text
and error. For downstream rejection, the runtime captures the output variable
or the workspace-contained output file before retracting it. The checkpoint
stores `output_retry_context` separately from successful outputs and workflow
variables. Only the candidate belonging to the immediately preceding attempt
is eligible. Initial execution and a later loop iteration never inherit it.

After same-Session repair is exhausted, the next formal attempt still uses a new Session, the frozen input and the same
automatic retry budget. After resolving workflow templates, the Agent appends
the candidate and feedback as JSON-quoted data with a request to preserve correct
content and repair the errors and directly dependent fields. Model-produced
braces are never resolved as workflow variables. Complete output passes every
normal gate again before propagation or file publication.

The latest context survives scheduled retry/checkpoint recovery. A subsequent
attempt replaces or clears it; it is not copied into attempt history or cost
records. It contains private task content and follows the same access controls
as task checkpoints, rather than being written to ordinary logs. Old task files
without this field deserialize with an empty context.
