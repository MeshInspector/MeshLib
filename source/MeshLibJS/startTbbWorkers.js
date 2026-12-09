// --pre-js: starts the TBB workers before the module factory resolves, so the first calls already run on all threads
Module['postRun'] = [].concat(Module['postRun'] || [], () => wasmExports['MR_startTbbWorkers']());
