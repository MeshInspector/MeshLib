// --pre-js: starts the TBB workers before createMeshLib() resolves, so the first calls already run on all threads
Module['postRun'] = [].concat(Module['postRun'] || [], () => Module['startTbbWorkers']());
