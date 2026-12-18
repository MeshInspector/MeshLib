#pragma once

#include "exports.h"
#include "MRRibbonMenuItem.h"
#include <MRMesh/MRTimer.h>
#include <functional>

namespace MR
{

class RibbonMenuItemAdder
{
public:
    using Factory = std::function<std::shared_ptr<RibbonMenuItem>()>;

    /// calls RibbonSchemaHolder::addItem( item_ = item );
    MRVIEWER_API RibbonMenuItemAdder( std::shared_ptr<RibbonMenuItem> item );

    /// calls RibbonSchemaHolder::addItem( item_ = factory(), ... ), and keeps the factory for RibbonSchemaHolder::resetItem
    MRVIEWER_API RibbonMenuItemAdder( Factory factory );

    /// calls RibbonSchemaHolder::delItem( item_ );
    MRVIEWER_API ~RibbonMenuItemAdder();

private:
    std::shared_ptr<RibbonMenuItem> item_;
};

template<typename T>
class RibbonMenuItemAdderT : RibbonMenuItemAdder
{
public:
    static_assert( std::is_base_of_v<RibbonMenuItem, T> );

    template<typename... Args>
    RibbonMenuItemAdderT( Args&&... args ) : RibbonMenuItemAdder( makeFactory_( std::forward<Args>( args )... ) )
    {
    }
private:
    template<typename... Args>
    static Factory makeFactory_( Args&&... args )
    {
        return [...args = std::decay_t<Args>( std::forward<Args>( args ) )] () -> std::shared_ptr<RibbonMenuItem>
        {
            MR_TIMER;
            return std::make_shared<T>( args... );
        };
    }
};

/// registers plugin on module loading, and unregister plugin on module unloading
#define MR_REGISTER_RIBBON_ITEM(pluginType) \
    static MR::RibbonMenuItemAdderT<pluginType> ribbonMenuItemAdder##pluginType##_;

} //namespace MR
