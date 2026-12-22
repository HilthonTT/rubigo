import { DocsNav, MobileDocsNav } from "@/components/docs-sidebar";
import { DocsOutline } from "@/components/docs-outline";
import { DocsPager } from "@/components/docs-pager";

export default function DocsLayout({
    children,
}: {
    children: React.ReactNode;
}) {
    return (
        <div className="mx-auto flex max-w-7xl gap-10 px-4 py-10 sm:px-6">
            <aside className="hidden w-60 shrink-0 lg:block">
                <div className="scroll-subtle sticky top-24 max-h-[calc(100vh-7rem)] overflow-y-auto pb-8 pr-3">
                    <DocsNav />
                </div>
            </aside>
            <main className="min-w-0 flex-1 pb-8">
                <MobileDocsNav />
                <article className="prose max-w-3xl prose-headings:tracking-tight prose-h1:text-4xl prose-h1:font-extrabold">
                    {children}
                </article>
                <div className="max-w-3xl">
                    <DocsPager />
                </div>
            </main>
            <aside className="hidden w-52 shrink-0 xl:block">
                <div className="scroll-subtle sticky top-24 max-h-[calc(100vh-7rem)] overflow-y-auto pb-8">
                    <DocsOutline />
                </div>
            </aside>
        </div>
    );
}
