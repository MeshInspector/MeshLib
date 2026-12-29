#include "MRProgressBar.h"
#include "MRViewer.h"
#include "ImGuiMenu.h"
#include "ImGuiHelpers.h"
#include "MRFrameRedrawRequest.h"
#include "MRImGui.h"
#include "MRRibbonButtonDrawer.h"
#include "MRRibbonConstants.h"
#include "MRUIStyle.h"
#include "MRCommandLoop.h"
#include "MRColorTheme.h"
#include "MRRibbonFontManager.h"
#include "MRRibbonFontHolder.h"
#include "MRRibbonMenu.h"
#include "MRUITestEngine.h"
#include "MRImGuiMultiViewport.h"
#include "imgui_internal.h"
#include "MRI18n.h"
#include "MRMesh/MRProtectedRun.h"
#include "MRMesh/MRQueue.h"
#include "MRMesh/MRSystem.h"
#include "MRMesh/MRTimeRecord.h"
#include "MRPch/MRSpdlog.h"
#include "MRPch/MRWasm.h"
#include <GLFW/glfw3.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <thread>

#if defined( __EMSCRIPTEN__ )
#if  !defined( __EMSCRIPTEN_PTHREADS__ )
namespace
{
std::function<void()> staticTaskForLaterCall;
void asyncCallTask( void * )
{
    if ( staticTaskForLaterCall )
        staticTaskForLaterCall();
    staticTaskForLaterCall = {};
}
}
#endif
extern "C" {

EMSCRIPTEN_KEEPALIVE bool emsIsProgressBarOrdered()
{
    return MR::ProgressBar::isOrdered();
}
}
#endif

namespace MR
{

namespace
{

class ProgressBarImpl
{
public:
    static ProgressBarImpl& instance();

    ProgressBarImpl();
    ~ProgressBarImpl();

    void initialize_( std::string title, int taskCount, std::function<void()> postInit);

    // stores and logs the time of the finished operation, and returns its post-processing
    std::function<void()> takeFinished_();

    // cover task execution with try catch block (in release only)
    // if catches exception shows error in main thread overriding user defined main thread post-processing
    void tryRun_( const std::function<void ()>& task );

    float lastOperationTimeSec_{ -1.0f };
    Time operationStartTime_;
    std::atomic<float> progress_;
    std::atomic<int> currentTask_, taskCount_;
    std::mutex mutex_;
    std::string taskName_, title_;
    bool overrideTaskName_{ false };

    FrameRedrawRequest frameRequest_;

    // parameter is needed for logging progress
    std::atomic<int> percents_;

    std::thread thread_;
    std::function<void()> onFinish_;

    std::atomic<bool> allowCancel_;
    std::atomic<bool> canceled_;
    std::atomic<bool> finished_;
    // notified on finished_, guarded by mutex_
    std::condition_variable finishedCV_;
    // the ordered operation is finished, and it must be completed without opening the dialog
    bool skipDialog_{ false };
    ImGuiID setupId_ = ImGuiID( -1 );

    bool isOrdered_{ false };

    // operations ordered while another one was, each started after the post-processing of the one before it;
    // not guarded, so `order*` must be called in the main thread
    Queue<std::function<void()>> pendingOrders_;

    // see `callWhenIdle`, not guarded as well
    Queue<std::function<void()>> onIdle_;

    // this is needed to show full progress before closing
    bool closeDialogNextFrame_{ false };

    ThreadRootTimeRecord rootTimeRecord_{ "Progress" };
};

ProgressBarImpl& ProgressBarImpl::instance()
{
    static ProgressBarImpl inst;
    return inst;
}

ProgressBarImpl::ProgressBarImpl() :
    progress_( 0.0f ), currentTask_( 0 ), taskCount_( 1 ),
    taskName_( "Current task" ), title_( "Sample Title" ),
    canceled_{ false }, finished_{ false }
{}

ProgressBarImpl::~ProgressBarImpl()
{
    canceled_ = true;
    if ( thread_.joinable() )
        thread_.join();
}

void ProgressBarImpl::initialize_( std::string title, int taskCount, std::function<void()> postInit)
{
    if ( finished_ && thread_.joinable() )
        thread_.join();

    progress_ = 0.0f;

    taskCount_ = taskCount;
    currentTask_ = 0;
    if ( taskCount_ == 1 )
        currentTask_ = 1;

    closeDialogNextFrame_ = false;
    skipDialog_ = false;
    canceled_ = false;
    finished_ = false;

    {
        std::unique_lock lock( mutex_ );
        title_ = std::move( title );
    }

    frameRequest_.reset();
    operationStartTime_ = std::chrono::system_clock::now();
    if ( postInit )
        postInit();
}

std::function<void()> ProgressBarImpl::takeFinished_()
{
    if ( isOrdered_ )
    {
        const float time = float( ( std::chrono::duration_cast< std::chrono::milliseconds >( std::chrono::system_clock::now() - operationStartTime_ ) ).count() ) * 1e-3f;
        lastOperationTimeSec_ = time;
        spdlog::info( "Operation \"{}\" time  - {} sec", title_, lastOperationTimeSec_ );
        if ( !skipDialog_ )
            pushNotification( { .header = fmt::format( "{:.2f} sec", time < 5.e-3f ? 0.f : time ),
                                .text = title_, .type = NotificationType::Time,.tags = NotificationTags::Report } );
    }
    isOrdered_ = false;
    skipDialog_ = false;
    return std::exchange( onFinish_, {} );
}

void ProgressBarImpl::tryRun_( const std::function<void ()>& task )
{
    auto maybeOk = protectedRun( task );
    if ( !maybeOk )
    {
        onFinish_ = [msg = std::move( maybeOk.error() )]
        {
            showError( msg.c_str() );
        };
    }
}

} //anonymous namespace

namespace ProgressBar
{

void setup()
{
    auto& instance = ProgressBarImpl::instance();

    // while an operation is ordered, open over any other modal to block the UI until its post-processing;
    // every frame, since a popup opened with ImGui::OpenPopup can close it
    if ( instance.isOrdered_ && !instance.skipDialog_ && instance.setupId_ != ImGuiID( -1 ) )
        ImGui::OpenTopPriorityPopup( instance.setupId_ );

    instance.setupId_ = ImGui::GetID( "###GlobalProgressBarPopup" );
    const Vector2f windowSize( 440.0f * UI::scale(), 144.0f * UI::scale() );
    auto& viewer = getViewerInstance();
    ImGuiMV::SetNextWindowPosMainViewport( 0.5f * ( Vector2f( viewer.framebufferSize ) - windowSize ), ImGuiCond_Appearing );
    ImGui::SetNextWindowSize( windowSize, ImGuiCond_Always );
    std::function<void()> onFinish;
    if ( ImGui::BeginModalNoAnimation( "###GlobalProgressBarPopup", nullptr, ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoTitleBar ) )
    {
        UI::TestEngine::TreeGuard testEngineGuard( "ProgressBar" );

        instance.frameRequest_.reset();

#if !defined( __EMSCRIPTEN__ ) || defined( __EMSCRIPTEN_PTHREADS__ )
        RibbonFontHolder smallFont( RibbonFontManager::FontType::Small );
        ImGui::PushStyleColor( ImGuiCol_Text, StyleConsts::ProgressBar::textColor.getUInt32() );
        ImGui::SetCursorPos( ImVec2( 32.0f * UI::scale(), 20.0f * UI::scale() ) );
        {
            std::unique_lock lock( instance.mutex_ );
            if ( instance.overrideTaskName_ )
            {
                ImGui::Text( "%s : %s", instance.title_.c_str(), instance.taskName_.c_str() );
            }
            else if ( instance.taskCount_ > 1 )
            {
                ImGui::Text( "%s :", instance.title_.c_str() );
                ImGui::SameLine();
                ImGui::Text( "%s (%d/%d)\n", instance.taskName_.c_str(), ( int )instance.currentTask_, ( int )instance.taskCount_ );
            }
            else
            {
                ImGui::Text( "%s", instance.title_.c_str() );
            }
        }
        ImGui::PopStyleColor();
        smallFont.popFont();

        auto progress = (float)instance.progress_;
        ImGui::SetCursorPos( ImVec2( 32.0f * UI::scale(), 56.0f * UI::scale() ) );
        UI::progressBar( progress, ImVec2( 380.0f * UI::scale(), 12.0f * UI::scale() ) );

        if ( instance.allowCancel_ )
        {
            ImVec2 btnSize = ImVec2( 90.0f * UI::scale(), 28.0f * UI::scale() );
            ImGui::SetCursorPos( ImVec2( ( windowSize.x - btnSize.x ) * 0.5f, 92.0f * UI::scale() ) );
            if ( !instance.canceled_ )
            {
                if ( UI::button( _tr( "Cancel" ), btnSize, ImGuiKey_Escape ) )
                {
                    std::unique_lock lock( instance.mutex_ );
                    spdlog::info( "Operation progress: \"{}\" - Canceling", instance.title_ );
                    instance.canceled_ = true;
                }
            }
            else
            {
                ImGui::Text( "%s", _tr( "Canceling..." ) );
            }
        }
#else
        auto textSize = ImGui::CalcTextSize( _tr( "Operation is in progress, please wait..." ) );
        ImGui::SetCursorPos( 0.5f * ( windowSize - Vector2f( textSize ) ) );
        ImGui::Text( "%s", _tr( "Operation is in progress, please wait..." ) );
#endif
        if ( instance.closeDialogNextFrame_ )
        {
            instance.closeDialogNextFrame_ = false;
            ImGui::CloseCurrentPopup();
            getViewerInstance().incrementForceRedrawFrames( 1, true );
        }
        if ( instance.finished_ )
        {
            instance.closeDialogNextFrame_ = true;
            onFinish = instance.takeFinished_();
            getViewerInstance().incrementForceRedrawFrames();
        }
        ImGui::EndPopup();
    }
    else if ( instance.isOrdered_ && instance.skipDialog_ )
    {
        onFinish = instance.takeFinished_();
        getViewerInstance().incrementForceRedrawFrames();
    }
    // important to be after `isOrdered_=false` and `closeDialogNextFrame_=true` to handle progress bar ordered in `onFinish`,
    // and out of the popup, so that popups enqueued in `onFinish` open after the progress bar instead of nested in it
    if ( onFinish )
        onFinish();
    // then start the next waiting operation, unless `onFinish` ordered one
    if ( !instance.isOrdered_ && !instance.pendingOrders_.empty() )
    {
        auto nextOrder = std::move( instance.pendingOrders_.front() );
        instance.pendingOrders_.pop();
        nextOrder();
    }
    while ( !instance.isOrdered_ && !instance.onIdle_.empty() )
    {
        auto func = std::move( instance.onIdle_.front() );
        instance.onIdle_.pop();
        func();
    }
}

void callWhenIdle( std::function<void()> func )
{
    auto& instance = ProgressBarImpl::instance();
    if ( instance.isOrdered_ )
        instance.onIdle_.push( std::move( func ) );
    else
        func();
}

void onFrameEnd()
{
    // this is needed to prevent unexpected closing on progress bar window in:
    // ImGui::NewFrame() / ImGui::UpdateMouseMovingWindowNewFrame() / ImGui::FocusWindow()
    // that can happen if progress bar is ordered on clicking to the window
    // (for example on finish editing some InputFloat, clicking on window makes ImGui think this window is moving
    //  and close progress bar modal before it starts, task of progress bar is going but post-processing is not)
    auto& inst = ProgressBarImpl::instance();
    if ( !inst.isOrdered_ || inst.skipDialog_ )
        return;
    auto ctx = ImGui::GetCurrentContext();
    if ( !ctx )
        return;
    if ( !ctx->MovingWindow )
        return;
    if ( std::string( ctx->MovingWindow->Name ).ends_with( "###GlobalProgressBarPopup" ) )
        return;
    ctx->MovingWindow = nullptr;
}

void order( const char* name, const std::function<void()>& task, int taskCount )
{
    return orderWithMainThreadPostProcessing(
        name,
        [task] ()
    {
        task(); return [] ()
        {};
    },
        taskCount );
}

void orderWithMainThreadPostProcessing( const char* name, TaskWithMainThreadPostProcessing task, int taskCount )
{
    auto& instance = ProgressBarImpl::instance();

    // another operation is ordered: `setup` starts this one after its post-processing
    if ( instance.isOrdered_ )
    {
        instance.pendingOrders_.push( [name = std::string( name ), task = std::move( task ), taskCount]
        {
            orderWithMainThreadPostProcessing( name.c_str(), task, taskCount );
        } );
        return;
    }

    if ( isFinished() && instance.thread_.joinable() )
        instance.thread_.join();

    instance.isOrdered_ = true;

    auto postInit = [&instance, task]
    {
#if !defined( __EMSCRIPTEN__ ) || defined( __EMSCRIPTEN_PTHREADS__ )
        instance.thread_ = std::thread( [&instance, task]
        {
            registerThreadRootTimeRecord( instance.rootTimeRecord_ );
            SetCurrentThreadName( "ProgressBar" );

            instance.tryRun_( [&instance, task]
            {
                instance.onFinish_ = task();
            } );
            finish();

            unregisterThreadRootTimeRecord( instance.rootTimeRecord_ );
        } );
#else
        staticTaskForLaterCall = [&instance, task]
        {
            instance.tryRun_( [&instance, task]
            {
                instance.onFinish_ = task();
            } );
            finish();
        };
        emscripten_async_call( asyncCallTask, nullptr, 200 );
#endif
    };

    instance.initialize_( name, taskCount, postInit );

    // 2 here to make sure that it will request frame even if triggered within a bad timing inside current frame
    // for example: drop callback in WASM (which is called from "async" js loop)
    getViewerInstance().incrementForceRedrawFrames( 2 );
}

bool tryRunBeforeOrder( const char* name, TaskWithMainThreadPostProcessing task, float maxWaitSec, int taskCount )
{
    auto& instance = ProgressBarImpl::instance();
    // an ordered operation needs frames to finish
    if ( instance.isOrdered_ )
    {
        orderWithMainThreadPostProcessing( name, std::move( task ), taskCount );
        return false;
    }
#if defined( __EMSCRIPTEN__ ) && !defined( __EMSCRIPTEN_PTHREADS__ )
    (void)maxWaitSec;
    instance.isOrdered_ = true;
    instance.initialize_( name, taskCount, {} );
    instance.tryRun_( [&instance, &task]
    {
        instance.onFinish_ = task();
    } );
    finish();
    getViewerInstance().incrementForceRedrawFrames( 2 );
#else
    orderWithMainThreadPostProcessing( name, std::move( task ), taskCount );
#ifdef __EMSCRIPTEN__
    // with all threads of the pool taken, a new thread starts only after the main thread returns to the browser
    (void)maxWaitSec;
    return false;
#else
    const auto finished = [&instance] { return instance.finished_.load(); };
    std::unique_lock lock( instance.mutex_ );
    if ( maxWaitSec >= 1e6f )
        instance.finishedCV_.wait( lock, finished );
    else if ( !instance.finishedCV_.wait_for( lock, std::chrono::duration<float>( maxWaitSec > 0 ? maxWaitSec : 0 ), finished ) )
        return false; // `setup` opens the dialog in the next frame
#endif
#endif
    // `setup` calls the post-processing in the next frame out of any window, as always
    instance.skipDialog_ = true;
    return true;
}

void orderWithManualFinish( const char* name, std::function<void ()> task, int taskCount )
{
    auto& instance = ProgressBarImpl::instance();

    // another operation is ordered: `setup` starts this one after its post-processing
    if ( instance.isOrdered_ )
    {
        instance.pendingOrders_.push( [name = std::string( name ), task = std::move( task ), taskCount]
        {
            orderWithManualFinish( name.c_str(), task, taskCount );
        } );
        return;
    }

    if ( isFinished() && instance.thread_.joinable() )
        instance.thread_.join();

    instance.isOrdered_ = true;

    auto postInit = [&instance, task]
    {
        // finalizer is not required
        instance.onFinish_ = {};
#if !defined( __EMSCRIPTEN__ ) || defined( __EMSCRIPTEN_PTHREADS__ )
        instance.thread_ = std::thread( [&instance, task]
        {
            registerThreadRootTimeRecord( instance.rootTimeRecord_ );
            SetCurrentThreadName( "ProgressBar" );

            instance.tryRun_( [task]
            {
                task();
            } );

            unregisterThreadRootTimeRecord( instance.rootTimeRecord_ );
        } );
#else
        staticTaskForLaterCall = [&instance, task]
        {
            instance.tryRun_( [task]
            {
                task();
            } );
        };
        emscripten_async_call( asyncCallTask, nullptr, 200 );
#endif
    };

    instance.initialize_( name, taskCount, postInit );

    // 2 here to make sure that it will request frame even if triggered within a bad timing inside current frame
    // for example: drop callback in WASM (which is called from "async" js loop)
    getViewerInstance().incrementForceRedrawFrames( 2 );
}

bool isCanceled()
{
    return ProgressBarImpl::instance().canceled_;
}

bool isFinished()
{
    return ProgressBarImpl::instance().finished_;
}

float getProgress()
{
    return ProgressBarImpl::instance().progress_;
}

float getLastOperationTime()
{
    return ProgressBarImpl::instance().lastOperationTimeSec_;
}

const std::string& getLastOperationTitle()
{
    return ProgressBarImpl::instance().title_;
}

bool setProgress( float p )
{
    auto& instance = ProgressBarImpl::instance();
    if ( p == instance.progress_ )
        return !instance.canceled_; // fast path if the progress value has not changed

    int newPercents = int( p * 100.0f );
    int percents = instance.percents_;
    if ( percents != newPercents && instance.percents_.compare_exchange_strong( percents, newPercents ) )
    {
        std::unique_lock lock( instance.mutex_ );
        spdlog::info( "Operation progress: \"{}\" - {}%", instance.title_, newPercents );
    }

    assert( p >= instance.progress_ ); // the progress must not jump backward
    assert( p <= 1 ); // the progress must not exceed 100%
    instance.progress_ = p;
    instance.frameRequest_.requestFrame();
    return !instance.canceled_;
}

void setTaskCount( int n )
{
    ProgressBarImpl::instance().taskCount_ = n;
}

void finish()
{
    auto& instance = ProgressBarImpl::instance();
    {
        std::unique_lock lock( instance.mutex_ );
        instance.finished_ = true;
    }
    instance.finishedCV_.notify_all();
    instance.frameRequest_.requestFrame();
}

bool isOrdered()
{
    return ProgressBarImpl::instance().isOrdered_;
}

void nextTask()
{
    auto& instance = ProgressBarImpl::instance();
    if ( instance.currentTask_ != instance.taskCount_ )
    {
        ++instance.currentTask_;
        callBackSetProgress( 0.0f );
    }
}

void nextTask( const char* s )
{
    {
        std::unique_lock lock( ProgressBarImpl::instance().mutex_ );
        ProgressBarImpl::instance().taskName_ = s;
    }
    nextTask();
}

void forceSetTaskName( std::string taskName )
{
    auto& instance = ProgressBarImpl::instance();
    std::unique_lock lock( instance.mutex_ );
    instance.taskName_ = std::move( taskName );
    instance.overrideTaskName_ = true;
}

void resetTaskName()
{
    auto& instance = ProgressBarImpl::instance();
    std::unique_lock lock( instance.mutex_ );
    instance.overrideTaskName_ = false;
    instance.taskName_.clear();
}

bool callBackSetProgress( float p )
{
    auto& instance = ProgressBarImpl::instance();

    // set instance.allowCancel_ = true but write in memory only if it was false
    bool expected = false;
    instance.allowCancel_.compare_exchange_strong( expected, true, std::memory_order_relaxed );

    setProgress( ( p + float( instance.currentTask_ - 1 ) ) / instance.taskCount_ );
    return !instance.canceled_;
}

bool simpleCallBackSetProgress( float p )
{
    auto& instance = ProgressBarImpl::instance();

    // set instance.allowCancel_ = false but write in memory only if it was true
    bool expected = true;
    instance.allowCancel_.compare_exchange_strong( expected, false, std::memory_order_relaxed );

    setProgress( ( p + float( instance.currentTask_ - 1 ) ) / instance.taskCount_ );
    return true; // no cancel
}

void printTimingTree( double minTimeSec )
{
    auto& instance = ProgressBarImpl::instance();
    instance.rootTimeRecord_.minTimeSec = minTimeSec;
    instance.rootTimeRecord_.printTree();
}

} //namespace ProgressBar

} //namespace MR
