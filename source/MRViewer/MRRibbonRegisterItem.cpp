#include "MRRibbonRegisterItem.h"
#include "MRRibbonSchema.h"

namespace MR
{

RibbonMenuItemAdder::RibbonMenuItemAdder( std::shared_ptr<RibbonMenuItem> item ) : item_( std::move( item ) )
{
    RibbonSchemaHolder::addItem( item_ );
}

RibbonMenuItemAdder::RibbonMenuItemAdder( Factory factory ) : item_( factory() )
{
    // the item in the schema must be the one deleted in the destructor
    RibbonSchemaHolder::addItem( item_, [this, factory = std::move( factory )] { return item_ = factory(); } );
}

RibbonMenuItemAdder::~RibbonMenuItemAdder()
{
    RibbonSchemaHolder::delItem( item_ );
}

} //namespace MR
