#pragma once // This is needed solely to make C bindings happy, as only they include this file directly.

#include <vector>

namespace MR
{

template<typename ObjectT>
std::shared_ptr<ObjectT> asSelectivityType( std::shared_ptr<Object> obj, const ObjectSelectivityType& type )
{
    auto visObj = std::dynamic_pointer_cast<ObjectT>( std::move( obj ) );
    if ( !visObj )
        return visObj;
    switch ( type )
    {
    case ObjectSelectivityType::Selectable:
    case ObjectSelectivityType::LocalSelectable:
        if ( visObj->isAncillary() )
            visObj.reset();
        break;
    case ObjectSelectivityType::Selected:
    case ObjectSelectivityType::LocalSelected:
        if ( !visObj->isSelected() )
            visObj.reset();
        break;
    case ObjectSelectivityType::Any:
        break;
    }
    return visObj;
}

template<typename ObjectT>
void appendObjectFromTreeRecursive( std::shared_ptr<Object> obj, std::vector<std::shared_ptr<ObjectT>>& res, const ObjectSelectivityType& type )
{
    if ( !obj )
        return;

    switch ( type )
    {
    case ObjectSelectivityType::Selectable:
    case ObjectSelectivityType::Selected:
        if ( obj->isAncillary() )
            return;
    case ObjectSelectivityType::LocalSelectable:
    case ObjectSelectivityType::LocalSelected:
    case ObjectSelectivityType::Any:
        break;
    }

    if ( auto visObj = asSelectivityType<ObjectT>( obj, type ) )
        res.push_back( visObj );
    for ( const auto& child : obj->children() )
        appendObjectFromTreeRecursive( child, res, type );
}

template<typename ObjectT>
std::vector<std::shared_ptr<ObjectT>> getAllObjectsInTree( Object* root, const ObjectSelectivityType& type/* = ObjectSelectivityType::Selectable*/ )
{
    std::vector<std::shared_ptr<ObjectT>> res;
    if ( !root )
        return res;

    for ( const auto& child : root->children() )
        appendObjectFromTreeRecursive( child, res, type );

    return res;
}

template<typename ObjectT>
std::vector<std::shared_ptr<ObjectT>> getTopmostObjects( Object* root, const ObjectSelectivityType& type/* = ObjectSelectivityType::Selectable*/, bool visibilityCheck/* = false*/)
{
    std::vector<std::shared_ptr<ObjectT>> res;
    if ( !root )
        return res;

    std::vector<Object*> todo; // not MR::Vector, which would get into Python bindings from here and break stub generation
    todo.push_back( root );
    while ( !todo.empty() )
    {
        root = todo.back();
        todo.pop_back();
        const auto & children = root->children();
        for ( const auto& child : children )
        {
            if ( !child || ( visibilityCheck && !child->isVisible() ) )
                continue;
            if ( auto visObj = asSelectivityType<ObjectT>( child, type ) )
                res.push_back( std::move( visObj ) );
            else
                todo.push_back( child.get() );
        }
    }

    return res;
}

template<typename ObjectT>
std::shared_ptr<ObjectT> getDepthFirstObject( Object* root, const ObjectSelectivityType& type )
{
    if ( !root )
        return {};

    std::vector<Object*> todo; // not MR::Vector, which would get into Python bindings from here and break stub generation
    todo.push_back( root );
    while ( !todo.empty() )
    {
        root = todo.back();
        todo.pop_back();
        const auto & children = root->children();
        for ( const auto& child : children )
            if ( auto visObj = asSelectivityType<ObjectT>( child, type ) )
                return visObj;
        for ( auto it = children.rbegin(); it != children.rend(); ++it )
        {
            if ( auto * child = it->get() )
                todo.push_back( child );
        }
    }
    return {};
}

}
