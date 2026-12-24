# Agent output file lifecycle

An Agent node can set `node_params.clear_output_before_attempt=true` when its
output must belong to the current attempt. Core removes only that node's
configured output file before prompt reads or session startup. The option is
off by default. It requires `save_output_to_file=true` and a resolved path inside
the task workspace. Every existing path component below the configured workspace
root is checked for symbolic links; links, directories and parent traversal (`..`)
fail closed. The configured workspace root itself may use a filesystem alias.

Path variables resolve from parameter declarations, without reading file bodies.
Paths that depend on file-variable contents are rejected; cleanup never removes
the input source file to obtain its contents.
Cleanup failure may consume the normal retry budget but cannot auto-skip into
downstream validation. A file that could not be removed is never treated as a
new attempt's successful output.
The existing saved retry context remains available after removal, so formal
validation retries can still include the previous candidate and error.

After an empty response, transport failure or rejected JSON, the previous file
cannot be mistaken for new output. This contract does not clear a downstream
validator's acceptance or receipt: the validator owns those artifacts and must
invalidate them when it checks a new attempt. Re-running only a downstream post
processor does not execute this cleanup and must continue checking accepted hashes.
