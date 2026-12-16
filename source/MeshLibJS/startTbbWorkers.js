// --pre-js: starts the TBB workers before the module factory resolves, so the first calls already run on all threads
// Module.postRun may already hold the caller's function or array of functions: keep them and append ours;
// the export is taken from wasmExports since strip_export_glue.py drops its _MR_ variable
Module['postRun'] = [].concat(Module['postRun'] || [], () => wasmExports['MR_startTbbWorkers']());
