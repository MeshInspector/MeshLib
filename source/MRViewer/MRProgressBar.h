#pragma once

#include "exports.h"
#include <functional>
#include <string>

namespace MR
{

// Utilities to show application progress bar for long operations
namespace ProgressBar
{

/// function that returns post-processing function to be called in main UI thread
using TaskWithMainThreadPostProcessing = std::function< std::function<void()>() >;

/// this function should be called only once for each frame (it is called in MR::Menu (MR::RibbonMenu))
MRVIEWER_API  void setup();

/// call this function on frame end
MRVIEWER_API  void onFrameEnd();

/// this shall be called in order to start concurrent task execution with progress bar display
/// if another operation is ordered, starts after its post-processing, also if that one is canceled; waiting operations start in the order of calls
/// please call setup() first, otherwise this function just execute task directly
MRVIEWER_API  void order(const char * name, const std::function<void()>& task, int taskCount = 1 );

/// in this version the task returns a function to be executed in main thread
/// if another operation is ordered, starts after its post-processing, also if that one is canceled; waiting operations start in the order of calls
/// please call setup() first, otherwise this function just execute task directly
MRVIEWER_API  void orderWithMainThreadPostProcessing( const char* name, TaskWithMainThreadPostProcessing task, int taskCount = 1 );

/// starts the task in the progress thread and waits for it up to maxWaitSec in the calling (main) thread, showing nothing on screen.
/// If the task finishes in time, returns true: its post-processing is called in the next frame from setup(), as after any operation,
/// but the progress dialog does not open, so a fast operation neither flickers it nor takes the focus from the item the user works with.
/// Otherwise the progress dialog opens in the next frame, and false is returned.
/// Does not wait and returns false, after ordering the task as orderWithMainThreadPostProcessing does:
/// if another operation is ordered, and in the multi-threaded Emscripten build, where a new thread cannot start while the main thread waits.
/// In the single-threaded Emscripten build runs the task in place and returns true.
/// The task must not wait for the main thread (e.g. CommandLoop::runCommandFromGUIThread): it would stall until maxWaitSec passes.
/// \param maxWaitSec not positive - no waiting, 1e6 or more - no limit
MRVIEWER_API  bool tryRunBeforeOrder( const char* name, TaskWithMainThreadPostProcessing task, float maxWaitSec, int taskCount = 1 );

/// the task is spawned by the progress bar but the `finish` method is called from a callback
/// if another operation is ordered, starts after its post-processing, also if that one is canceled; waiting operations start in the order of calls
/// please call setup() first, otherwise this function just execute task directly
MRVIEWER_API  void orderWithManualFinish( const char * name, std::function<void ()> task, int taskCount = 1 );

MRVIEWER_API  bool isCanceled();

MRVIEWER_API  bool isFinished();

MRVIEWER_API  float getProgress();

/// returns time of last operation in seconds, returns -1.0f if no operation was performed
MRVIEWER_API  float getLastOperationTime();

/// returns title of the last operation
MRVIEWER_API  const std::string& getLastOperationTitle();

MRVIEWER_API  void nextTask();
MRVIEWER_API  void nextTask(const char * s);

MRVIEWER_API  void setTaskCount( int n );

/// set the current task's name without auto-updating progress value
MRVIEWER_API  void forceSetTaskName( std::string taskName );
MRVIEWER_API  void resetTaskName();

MRVIEWER_API  void finish();

/// returns true if progress bar was ordered and not finished
MRVIEWER_API  bool isOrdered();

/// calls the function in the main thread once no operation is ordered: after the post-processing of the last one, or right now if there is none;
/// must be called in the main thread
MRVIEWER_API  void callWhenIdle( std::function<void()> func );

/// sets new progress value (ignoring tasks) in [0,1], which must be not smaller than the previous value;
/// returns false if the user has pressed Cancel button;
/// thread-safe
MRVIEWER_API  bool setProgress( float p );

/// sets new progress value of the current task in [0,1], which must be not smaller than the previous value;
/// enables drawing Cancel button in Progress dialog, and returns false if the user has pressed it;
/// thread-safe
MRVIEWER_API  bool callBackSetProgress( float p );

/// sets new progress value of the current task in [0,1], which must be not smaller than the previous value;
/// disables drawing Cancel button in Progress dialog, always returns true;
/// thread-safe
MRVIEWER_API  bool simpleCallBackSetProgress( float p );

/// prints time tree of progress bar thread
/// \param minTimeSec omit printing records with time spent less than given value in seconds
MRVIEWER_API  void printTimingTree( double minTimeSec = 0.1 );

} //namespace ProgressBar

} //namespace MR
