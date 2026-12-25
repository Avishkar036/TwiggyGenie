import type { DemoRestaurantFixture } from '../types/restaurant'

/** Fictional UI examples only. Never use this fixture as Live/API restaurant data. */
export const DEMO_RESTAURANTS: readonly DemoRestaurantFixture[] = [
  {
    id: 'demo-restaurant-01',
    name: 'Juniper Moon Kitchen',
    cuisine: 'Fictional coastal plates',
    city: 'Pune',
    sampleRating: '4.7',
  },
  {
    id: 'demo-restaurant-02',
    name: 'Paper Lantern Noodles',
    cuisine: 'Fictional noodle bowls',
    city: 'Chennai',
    sampleRating: '4.4',
  },
  {
    id: 'demo-restaurant-03',
    name: 'Little Saffron Garden',
    cuisine: 'Fictional vegetarian',
    city: 'Bengaluru',
  },
  {
    id: 'demo-restaurant-04',
    name: 'Cloudberry Tiffin Club',
    cuisine: 'Fictional comfort food',
    city: 'Pune',
    sampleRating: '4.8',
  },
]
