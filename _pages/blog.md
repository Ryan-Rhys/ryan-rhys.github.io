---
layout: default
permalink: /blog/
title: Blog
seo_description: "Meditations, the blog of Ryan-Rhys Griffiths, with posts on topics such as self-petitioning for an EB-1A green card."
nav: true
nav_order: 9
pagination:
  enabled: true
  collection: posts
  permalink: /page/:num/
  per_page: 9
  sort_field: date
  sort_reverse: true
  trail:
    before: 1 # The number of links before the current page
    after: 3 # The number of links after the current page
---

<div class="post blog-landing">

{% assign blog_name_size = site.blog_name | size %}
{% assign blog_description_size = site.blog_description | size %}

{% if blog_name_size > 0 or blog_description_size > 0 %}

  <div class="header-bar blog-header">
    <h1>{{ site.blog_name }}</h1>
    {% if blog_description_size > 0 %}
      <p class="blog-subtitle">{{ site.blog_description }}</p>
    {% endif %}
  </div>
{% endif %}

{% assign all_tags = site.tags | sort %}
{% assign all_categories = site.categories | sort %}
{% if all_tags.size > 0 or all_categories.size > 0 %}

  <nav class="blog-filters" aria-label="Browse posts by tag or category">
    <ul>
      {% for category in all_categories %}
        <li>
          <a class="blog-filter" href="{{ category[0] | slugify | append: '/' | prepend: '/blog/category/' | relative_url }}">
            <i class="fa-solid fa-tag fa-xs" aria-hidden="true"></i> {{ category[0] }}
            <span class="blog-filter-count">{{ category[1].size }}</span>
          </a>
        </li>
      {% endfor %}
      {% for tag in all_tags %}
        <li>
          <a class="blog-filter" href="{{ tag[0] | slugify | append: '/' | prepend: '/blog/tag/' | relative_url }}">
            <i class="fa-solid fa-hashtag fa-xs" aria-hidden="true"></i> {{ tag[0] }}
            <span class="blog-filter-count">{{ tag[1].size }}</span>
          </a>
        </li>
      {% endfor %}
    </ul>
  </nav>
{% endif %}

{% if page.pagination.enabled %}
{% assign postlist = paginator.posts %}
{% assign is_first_page = false %}
{% if paginator.page == 1 %}
{% assign is_first_page = true %}
{% endif %}
{% else %}
{% assign postlist = site.posts %}
{% assign is_first_page = true %}
{% endif %}

{% assign featured_posts = site.posts | where: "featured", "true" %}
{% if is_first_page and featured_posts.size > 0 %}

  <section class="blog-section" aria-label="Pinned posts">
    <h2 class="blog-section-title"><i class="fa-solid fa-thumbtack fa-xs" aria-hidden="true"></i> Pinned</h2>
    <div class="blog-grid">
      {% for post in featured_posts %}
        {% include blog_card.liquid post=post %}
      {% endfor %}
    </div>
  </section>
{% endif %}

{% if is_first_page and postlist.size > 0 %}

  <section class="blog-section" aria-label="Latest post">
    {% include blog_card.liquid post=postlist.first hero=true %}
  </section>
  {% assign grid_offset = 1 %}
{% else %}
  {% assign grid_offset = 0 %}
{% endif %}

{% if postlist.size > grid_offset %}

  <section class="blog-section" aria-label="{% if is_first_page %}More posts{% else %}Posts{% endif %}">
    <div class="blog-grid">
      {% for post in postlist offset: grid_offset %}
        {% include blog_card.liquid post=post %}
      {% endfor %}
    </div>
  </section>
{% endif %}

{% if page.pagination.enabled %}
{% include pagination.liquid %}
{% endif %}

</div>
