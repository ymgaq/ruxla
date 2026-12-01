//! Procedural macros of ruxla: `#[derive(Tree)]`.

use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::quote;
use syn::{Data, DeriveInput, Fields, GenericParam, Ident, parse_macro_input};

/// The path of the crate that exports `Tree` and `Backend`: `::ruxla` if the
/// user depends on the facade, `::ruxla_core` otherwise.
fn core_path() -> TokenStream2 {
    match crate_name("ruxla") {
        Ok(FoundCrate::Name(n)) => {
            let id = Ident::new(&n, Span::call_site());
            return quote!(::#id);
        }
        Ok(FoundCrate::Itself) => return quote!(::ruxla),
        Err(_) => {}
    }
    match crate_name("ruxla-core") {
        Ok(FoundCrate::Name(n)) => {
            let id = Ident::new(&n, Span::call_site());
            quote!(::#id)
        }
        _ => quote!(::ruxla_core),
    }
}

/// Derives `Tree<B>` for a struct with named fields whose first type
/// parameter is the backend `B`.
///
/// Fields are leaves or nested pytrees, in order. Fields marked
/// `#[tree(static)]` are not leaves: they are copied unchanged (configuration
/// such as sizes) and must implement `Clone`.
#[proc_macro_derive(Tree, attributes(tree))]
pub fn derive_tree(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand(input) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

fn is_static(field: &syn::Field) -> syn::Result<bool> {
    let mut found = false;
    for attr in &field.attrs {
        if attr.path().is_ident("tree") {
            attr.parse_nested_meta(|m| {
                if m.path.is_ident("static") {
                    found = true;
                    Ok(())
                } else {
                    Err(m.error("expected `static`"))
                }
            })?;
        }
    }
    Ok(found)
}

fn expand(input: DeriveInput) -> syn::Result<TokenStream2> {
    let core = core_path();
    let name = &input.ident;
    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new_spanned(
            name,
            "derive(Tree) supports structs only",
        ));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(syn::Error::new_spanned(
            name,
            "derive(Tree) needs named fields",
        ));
    };
    let backend = input
        .generics
        .params
        .iter()
        .find_map(|p| match p {
            GenericParam::Type(t) => Some(t.ident.clone()),
            _ => None,
        })
        .ok_or_else(|| {
            syn::Error::new_spanned(name, "derive(Tree) needs a type parameter for the backend")
        })?;
    let other: Vec<&GenericParam> = input
        .generics
        .params
        .iter()
        .filter(|p| !matches!(p, GenericParam::Type(t) if t.ident == backend))
        .collect();
    let other_args: Vec<TokenStream2> = other
        .iter()
        .map(|p| match p {
            GenericParam::Type(t) => {
                let i = &t.ident;
                quote!(#i)
            }
            GenericParam::Lifetime(l) => {
                let l = &l.lifetime;
                quote!(#l)
            }
            GenericParam::Const(c) => {
                let i = &c.ident;
                quote!(#i)
            }
        })
        .collect();
    let where_clause = &input.generics.where_clause;
    let c = Ident::new("__RuxlaC", Span::call_site());

    let mut flatten = Vec::new();
    let mut unflatten = Vec::new();
    let mut rebuild = Vec::new();
    let mut select = Vec::new();
    let mut field_names = Vec::new();
    let mut defs = Vec::new();
    for f in &fields.named {
        let id = f.ident.as_ref().expect("named field");
        if is_static(f)? {
            unflatten.push(quote!(#id: ::core::clone::Clone::clone(&self.#id)));
            rebuild.push(quote!(#id: ::core::clone::Clone::clone(&self.#id)));
            select.push(quote!(#id: ::core::clone::Clone::clone(&on_true.#id)));
            continue;
        }
        let ty = &f.ty;
        flatten.push(quote!(<#ty as #core::Tree<#backend>>::flatten(&self.#id, leaves);));
        unflatten
            .push(quote!(#id: <#ty as #core::Tree<#backend>>::unflatten_like(&self.#id, leaves)));
        rebuild.push(quote!(#id: <#ty as #core::Tree<#backend>>::rebuild::<#c>(&self.#id, leaves)));
        select.push(
            quote!(#id: <#ty as #core::Tree<#backend>>::select(pred, &on_true.#id, &on_false.#id)),
        );
        field_names.push(id.to_string());
        defs.push(quote!(<#ty as #core::Tree<#backend>>::def(&self.#id)));
    }
    let name_str = name.to_string();
    // The parameters of the impl, without defaults (`T: Float = f32`).
    let params: Vec<GenericParam> = input
        .generics
        .params
        .iter()
        .cloned()
        .map(|mut p| {
            if let GenericParam::Type(t) = &mut p {
                t.default = None;
                t.eq_token = None;
            }
            p
        })
        .collect();
    let self_ty = quote!(#name<#backend #(, #other_args)*>);
    let on_ty = quote!(#name<#c #(, #other_args)*>);
    Ok(quote! {
        impl<#(#params),*> #core::Tree<#backend> for #self_ty #where_clause {
            type On<#c: #core::Backend> = #on_ty;
            fn flatten(&self, leaves: &mut ::std::vec::Vec<<#backend as #core::Backend>::Leaf>) {
                #(#flatten)*
            }
            fn unflatten_like(
                &self,
                leaves: &mut dyn ::core::iter::Iterator<Item = <#backend as #core::Backend>::Leaf>,
            ) -> Self {
                #name { #(#unflatten),* }
            }
            fn rebuild<#c: #core::Backend>(
                &self,
                leaves: &mut dyn ::core::iter::Iterator<Item = <#c as #core::Backend>::Leaf>,
            ) -> Self::On<#c> {
                #name { #(#rebuild),* }
            }
            fn def(&self) -> #core::TreeDef {
                #core::TreeDef::Struct {
                    name: ::std::string::String::from(#name_str),
                    fields: ::std::vec![#(::std::string::String::from(#field_names)),*],
                    children: ::std::vec![#(#defs),*],
                }
            }
            fn select(pred: #core::Bool<#backend>, on_true: &Self, on_false: &Self) -> Self {
                #name { #(#select),* }
            }
        }
    })
}
