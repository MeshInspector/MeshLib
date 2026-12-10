// --pre-js: starts the TBB workers before createMeshLib() resolves, so the first calls already run on all threads
// Module.postRun may already hold the caller's function or array of functions: keep them and append ours; names are quoted for Closure
Module['postRun'] = [].concat(Module['postRun'] || [], () => Module['startTbbWorkers']());
